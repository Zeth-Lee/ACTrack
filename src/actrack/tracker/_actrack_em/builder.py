# Adapted from LoRATv2 for explicit ACTrack-EM checkpoint loading.
from typing import Dict, Any

import torch

from .vitdet import ViT


def _load_sam3_checkpoint(checkpoint_path: str) -> Dict[str, Any]:
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if isinstance(ckpt, dict) and "model" in ckpt and isinstance(ckpt["model"], dict):
        ckpt = ckpt["model"]
    if not isinstance(ckpt, dict):
        raise ValueError("Unexpected checkpoint format")
    return ckpt


def _extract_vit_substate(ckpt: Dict[str, Any]) -> Dict[str, Any]:
    prefixes = (
        "detector.backbone.visual.trunk._orig_mod.",
        "detector.backbone.visual.trunk.",
        "backbone.visual.trunk._orig_mod.",
        "backbone.visual.trunk.",
    )
    substate: Dict[str, Any] = {}
    for k, v in ckpt.items():
        for p in prefixes:
            if k.startswith(p):
                substate[k[len(p):]] = v
                break
    if substate:
        return substate

    for p in ("trunk._orig_mod.", "trunk."):
        for k, v in ckpt.items():
            i = k.find(p)
            if i != -1:
                substate[k[i + len(p):]] = v
        if substate:
            return substate
    return substate


def build_sam3_vit_backbone(checkpoint_path: str) -> ViT:
    vit_backbone = ViT(
        img_size=1008,
        pretrain_img_size=336,
        patch_size=14,
        embed_dim=1024,
        depth=32,
        num_heads=16,
        mlp_ratio=4.625,
        norm_layer="LayerNorm",
        drop_path_rate=0.1,
        qkv_bias=True,
        use_abs_pos=True,
        tile_abs_pos=True,
        global_att_blocks=(7, 15, 23, 31),
        rel_pos_blocks=(),
        use_rope=True,
        use_interp_rope=True,
        window_size=24,
        pretrain_use_cls_token=True,
        retain_cls_token=False,
        ln_pre=True,
        ln_post=False,
        return_interm_layers=False,
        bias_patch_embed=False,
        compile_mode=None,
    )
    ckpt = _load_sam3_checkpoint(checkpoint_path)
    vit_state = _extract_vit_substate(ckpt)
    if not vit_state:
        raise KeyError("Could not find SAM3 ViT trunk weights in checkpoint")
    vit_backbone.load_state_dict(vit_state, strict=True)
    return vit_backbone
