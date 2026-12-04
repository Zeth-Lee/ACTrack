"""Run the Phase 2 matching model with its original checkpoint layout."""
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file

from .builder import build_sam3_vit_backbone
from .crop import crop, region_params, siamfc_params, template_mask
from .model import ACTrackEM

TEMPLATE_SIZE = 224
SEARCH_SIZE = 378
PATCH_SIZE = 14


def _read_weights(path):
    if path.suffix == ".safetensors":
        return load_file(str(path))
    weights = torch.load(path, map_location="cpu", weights_only=True)
    return weights.get("model", weights)


def _load_stage(model, path, phase):
    weights = _read_weights(path)
    # Adapter-only exports omit the frozen SAM3 tensors. Check the learned
    # inference parameters before calling the original LoRA merge hooks.
    if phase == 1:
        required = ["template_token_type_embed", "search_region_token_type_embed.0",
                    *(f"patch_embed.{name}" for name, _ in model.patch_embed.named_parameters()
                      if name.startswith(("proj_depth.", "proj_thermal.", "proj_event.", "fuse_proj.")))]
    else:
        required = ["search_region_token_type_embed.1",
                    *(f"heads.1.{name}" for name, _ in model.heads[1].named_parameters())]
    missing = [name for name in required if name not in weights]
    streams = (0, 1) if phase == 1 else (2,)
    for i in range(len(model.blocks)):
        for stream in streams:
            for layer in ("attn.qkv", "attn.proj", "mlp.fc1", "mlp.fc2"):
                base = f"blocks.{i}.{layer}.{stream}."
                if base + "weight" in weights:
                    continue
                parts = ("q.", "k.", "v.") if layer == "attn.qkv" else ("",)
                missing.extend(base + part + suffix for part in parts for suffix in ("lora.A", "lora.B")
                               if base + part + suffix not in weights)
    if missing:
        raise ValueError(f"Phase {phase} checkpoint {path} is missing {len(missing)} matching tensors: "
                         + ", ".join(missing[:6]))
    model.load_state_dict(weights, strict=False)


class ACTrackEMSequenceTracker:
    def __init__(self, sam3_checkpoint, phase1_checkpoint, phase2_checkpoint, device, dtype):
        paths = tuple(Path(path).expanduser() for path in (sam3_checkpoint, phase1_checkpoint, phase2_checkpoint))
        for label, path in zip(("SAM3", "Phase 1", "Phase 2"), paths):
            if not path.is_file():
                raise FileNotFoundError(f"ACTrack-EM {label} checkpoint not found: {path}")
        self.device = torch.device(device)
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("ACTrack-EM requires an available CUDA device for this configuration.")
        cast_methods = {"float16": "half", "float32": "float", "bfloat16": "bfloat16"}
        if dtype not in cast_methods:
            raise ValueError("actrack_em_dtype must be float16, float32, or bfloat16")
        self.dtype = getattr(torch, dtype)
        # The legacy Phase 2 layout has two 378 slots. Slot 0 is a reference
        # prefill; slot 1 has the trained localization head.
        with torch.no_grad():
            backbone = build_sam3_vit_backbone(str(paths[0]))
            # Cast only real floating-point weights, leaving complex RoPE buffers intact.
            getattr(backbone, cast_methods[dtype])()
            backbone.to(self.device)
            self.model = ACTrackEM(backbone, PATCH_SIZE, (TEMPLATE_SIZE,) * 2, ((SEARCH_SIZE,) * 2,) * 2,
                                   False, False, (False, False, False), 64, 64, 0.0, False, 4,
                                   "dte_split_residual_fusion", num_aux_templates=2)
            self.model.to(self.device, self.dtype).eval()
            _load_stage(self.model, paths[1], 1)
            _load_stage(self.model, paths[2], 2)
        self.caches = tuple(
            tuple(torch.empty(shape, device=self.device, dtype=self.dtype) for _ in range(2))
            for shape in self.model.get_kv_cache_shapes(1)
        )
        self.batch = torch.zeros(1, device=self.device, dtype=torch.int32)
        window = torch.hann_window(SEARCH_SIZE // PATCH_SIZE, periodic=False)
        self.window = torch.outer(window, window).flatten().to(self.device)
        self.mean = torch.tensor((0.485, 0.456, 0.406) * 2, device=self.device)[:, None, None]
        self.std = torch.tensor((0.229, 0.224, 0.225) * 2, device=self.device)[:, None, None]
        self.box = None

    def _image(self, image):
        # Copy PIL-backed arrays and keep crop arithmetic in float32.
        return torch.tensor(image, device=self.device).permute(2, 0, 1).float()

    def _model(self, action, **kwargs):
        return self.model(action=action, tasks=self.tasks, kv_caches=self.caches,
                          kv_cache_batch_idx=self.batch, **kwargs)

    def _crop(self, image, size, params):
        patch, adjusted = crop(image, size, params, self.padding_mean)
        patch.div_(255.0).sub_(self.mean).div_(self.std)
        return patch.to(self.dtype), adjusted

    def _template(self, image, size, factor, *, min_size=0):
        patch, adjusted = self._crop(image, size, siamfc_params(self.box, size, factor, min_size=min_size))
        return patch, template_mask(self.box, adjusted, size, PATCH_SIZE, self.device)

    @torch.inference_mode()
    def initialize(self, image, box, modality_id, embedding):
        with torch.autocast(device_type=self.device.type, enabled=False):
            image = self._image(image)
            self.box = np.asarray(box, dtype=np.float64)
            self.tasks = torch.tensor([modality_id], device=self.device)
            self.padding_mean = image.mean(dim=(-2, -1))
            self.tracked_frames = self.last_reference_update = 0
            initial = self._template(image, TEMPLATE_SIZE, 2.0)
            self.aux_templates = [initial, initial]
            self.pending_template = initial
            nlp = None if embedding is None else torch.as_tensor(embedding, device=self.device, dtype=self.dtype)
            self._model("init", z=initial[0], z_feat_masks=initial[1], nlp=nlp)
            self._prefill_reference(image)

    def _prefill_reference(self, image):
        patch, mask = self._template(image, SEARCH_SIZE, 5.0, min_size=10)
        self._model("update", index=0, x=patch, x_feat_mask=mask)

    @torch.inference_mode()
    def track(self, image, top_k, *, region=None):
        if self.box is None:
            raise RuntimeError("Initialize ACTrack-EM before tracking.")
        with torch.autocast(device_type=self.device.type, enabled=False):
            return self._track(image, top_k, region)

    def _track(self, image, top_k, region):
        height, width = image.shape[:2]
        image = self._image(image)
        params = (siamfc_params(self.box, SEARCH_SIZE, 5.0, min_size=10) if region is None
                  else region_params(region, SEARCH_SIZE))
        patch, (scale, translation) = self._crop(image, SEARCH_SIZE, params)
        output = self._model("track", index=1, x=patch)
        scores = output["score_map"].float().flatten().sigmoid()
        ranked = scores * 0.55 + self.window * 0.45
        # torch.max is the original decoder's first-index tie break.
        best_idx = ranked.argmax().reshape(1)
        count = min(max(int(top_k), 1), ranked.numel())
        if count > 1:
            ranked[best_idx] = -torch.inf
            indices = torch.cat((best_idx, ranked.topk(count - 1).indices))
        else:
            indices = best_idx
        confidences = scores[indices].cpu().numpy()
        if not np.isfinite(confidences).all():
            raise RuntimeError("ACTrack-EM produced a non-finite confidence.")
        boxes = (output["boxes"].reshape(-1, 4)[indices].float() * SEARCH_SIZE).cpu().numpy().astype(np.float64)
        boxes = boxes * np.tile(1.0 / scale, 2) + np.tile(-translation / scale, 2)
        limits = (width, height, width, height)
        boxes = np.clip(boxes, 0, limits)
        effective_region = np.clip(np.r_[-translation / scale, (SEARCH_SIZE - translation) / scale], 0, limits)
        valid = np.isfinite(boxes).all(axis=1) & (boxes[:, 2:] > boxes[:, :2]).all(axis=1)
        if valid[0]:
            self.box = boxes[0]

        self.tracked_frames += 1
        if (valid[0] and confidences[0] > 0.9
                and self.tracked_frames - self.last_reference_update >= self.tracked_frames // 5):
            # The latest accepted snapshot is the 378-pixel prefill reference;
            # on the next update it enters the two 224-pixel FIFO slots.
            self.aux_templates = [self.aux_templates[-1], self.pending_template]
            self.pending_template = self._template(image, TEMPLATE_SIZE, 2.0, min_size=10)
            for i, (template, mask) in enumerate(self.aux_templates):
                self._model("update_template", template_index=i, z=template, z_feat_mask=mask)
            self._prefill_reference(image)
            self.last_reference_update = self.tracked_frames
        candidates = [(self.box, float(confidences[0]))]
        candidates.extend((box, float(score)) for box, score, ok in zip(boxes[1:], confidences[1:], valid[1:]) if ok)
        return candidates, effective_region
