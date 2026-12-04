from __future__ import annotations

import numpy as np

from actrack.config import MotionConfig, TrackerConfig
from actrack.tracker.base import BaseTracker
from actrack.types import BBox, CandidatePrediction, TrackerOutput

MODALITY_IDS = {"rgb": 0, "rgbt": 1, "rgbe": 2, "rgbd": 3}


def load_language_embedding(path):
    import torch

    embedding = torch.load(path, map_location="cpu", weights_only=True)
    if isinstance(embedding, dict):
        features = embedding.get("y")
        if not isinstance(features, torch.Tensor) or features.ndim == 0 or features.shape[-1] != 4096:
            raise ValueError("The T5 file must contain a tensor `y` with 4096 features per token.")
        features = features.detach().float().reshape(-1, 4096)
        mask = embedding.get("mask")
        if mask is not None:
            mask = mask.reshape(-1).bool()
            if mask.numel() != len(features):
                raise ValueError("The T5 mask must have one entry per token.")
            features = features[mask]
        if features.shape[0] == 0:
            return np.zeros(4096, dtype=np.float32)
        embedding = features.mean(dim=0)
    return _language_vector(embedding)


def _language_vector(embedding):
    if embedding is None:
        return None
    embedding = np.asarray(embedding, dtype=np.float32)
    if embedding.size != 4096 or not np.isfinite(embedding).all():
        raise ValueError("ACTrack-EM requires a finite 4096-value T5 embedding.")
    return embedding.reshape(4096)


def _bbox(xyxy):
    x0, y0, x1, y1 = map(float, xyxy)
    return BBox(x0, y0, x1 - x0, y1 - y0)


def _matching_frame(rgb, auxiliary, modality):
    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
        raise ValueError("ACTrack-EM expects an H×W×3 uint8 RGB image.")
    if modality == "rgb":
        if auxiliary is not None:
            raise ValueError("An auxiliary image requires rgbd, rgbt, or rgbe modality.")
        return np.concatenate((rgb, rgb), axis=-1)
    if auxiliary is None:
        raise ValueError(f"Each {modality} frame requires its paired auxiliary image.")

    import cv2

    auxiliary = np.asarray(auxiliary)
    if auxiliary.ndim == 3 and auxiliary.shape[-1] == 1:
        auxiliary = auxiliary[..., 0]
    if auxiliary.ndim != 2 and not (auxiliary.ndim == 3 and auxiliary.shape[-1] == 3):
        raise ValueError(f"Expected grayscale or three-channel auxiliary image, got {auxiliary.shape}.")
    if auxiliary.dtype != np.uint8:
        auxiliary = auxiliary.astype(np.float32)
        lo, hi = float(auxiliary.min()), float(auxiliary.max())
        if not np.isfinite((lo, hi)).all():
            raise ValueError("The auxiliary image contains non-finite values.")
        auxiliary = (np.clip((auxiliary - lo) / (hi - lo) * 255.0, 0, 255).astype(np.uint8)
                     if hi > lo else np.zeros(auxiliary.shape, dtype=np.uint8))
    if auxiliary.ndim == 2:
        auxiliary = (cv2.applyColorMap(auxiliary, cv2.COLORMAP_JET)[..., ::-1] if modality == "rgbd"
                     else np.repeat(auxiliary[..., None], 3, axis=-1))
    if auxiliary.shape[:2] != rgb.shape[:2]:
        auxiliary = cv2.resize(auxiliary, (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_LINEAR)
    return np.concatenate((rgb, auxiliary), axis=-1)


class ACTrackEMTracker(BaseTracker):
    def __init__(self, cfg: TrackerConfig, motion_cfg: MotionConfig):
        from ._actrack_em.sequence import ACTrackEMSequenceTracker

        self._model = ACTrackEMSequenceTracker(
            motion_cfg.sam3_checkpoint, cfg.actrack_em_phase1_checkpoint, cfg.actrack_em_phase2_checkpoint,
            cfg.actrack_em_device, cfg.actrack_em_dtype,
        )
        self._rgb_expand_ratio = motion_cfg.search_expand_ratio
        self.modality = "rgb"
        self._last_search_anchor = None
        self._last_effective_search_region = None

    def initialize(self, image, init_bbox, *, modality="rgb", auxiliary_frame=None, language_embedding=None):
        if modality not in MODALITY_IDS:
            raise ValueError(f"Unsupported ACTrack-EM modality {modality!r}; choose from {', '.join(MODALITY_IDS)}.")
        if not np.isfinite(init_bbox.as_xyxy()).all() or min(init_bbox.w, init_bbox.h) <= 0:
            raise ValueError("The initialization box must have finite coordinates and positive width and height.")
        self._model.initialize(_matching_frame(image, auxiliary_frame, modality), init_bbox.as_xyxy(),
                               MODALITY_IDS[modality], _language_vector(language_embedding))
        self.modality = modality
        self._last_effective_search_region = None
        self._last_search_anchor = None

    def track(self, image, search_region, top_k, *, auxiliary_frame=None):
        h, w = image.shape[:2]
        # As in the RGB adapter, search_region is the raw SAM3 box, before
        # expansion. A None prior selects the original standalone SiamFC crop.
        region = None
        if search_region is not None:
            self._last_search_anchor = search_region.clamp(w, h)
            factor = self._rgb_expand_ratio if self.modality == "rgb" else 1.5
            region = np.asarray(self._last_search_anchor.expanded(factor).clamp(w, h).as_xyxy(), dtype=np.float64)
        else:
            self._last_search_anchor = _bbox(self._model.box) if self._model.box is not None else None
        candidates, effective_region = self._model.track(
            _matching_frame(image, auxiliary_frame, self.modality), top_k, region=region,
        )
        self._last_effective_search_region = BBox.from_xyxy(*effective_region).clamp(w, h)
        predictions = [CandidatePrediction(_bbox(box), score, "actrack_em") for box, score in candidates]
        return TrackerOutput(predictions[0], predictions, self._last_effective_search_region)

    def get_last_effective_search_region(self) -> BBox | None:
        return self._last_effective_search_region
