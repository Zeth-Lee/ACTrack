from typing import Tuple, Optional, Callable
import torch.nn as nn
from timm.layers import to_2tuple, PatchEmbed
import copy
import torch

class PatchEmbedNoSizeCheck(nn.Module):
    proj: nn.Conv2d
    norm: nn.LayerNorm
    patch_size: Tuple[int, int]

    def __init__(self,
                 in_chans: int = 6,
                 embed_dim: int = 768,
                 norm_layer: Optional[Callable] = None,
                 patch_size: Tuple[int, int] = (16, 16),
                 patch_embed_type: str = 'dte_split_residual_fusion'):  # H, W
        super().__init__()
        # The original direct-constructor assignments for patch_size and proj are missing.
        if patch_embed_type == 'dte_split_residual_fusion':
            self.proj_depth = nn.Conv2d(in_chans // 2, embed_dim, kernel_size=patch_size, stride=patch_size)
            self.proj_event = nn.Conv2d(in_chans // 2, embed_dim, kernel_size=patch_size, stride=patch_size)
            self.proj_thermal = nn.Conv2d(in_chans // 2, embed_dim, kernel_size=patch_size, stride=patch_size)
            self.fuse_proj = nn.Conv2d(embed_dim * 2, embed_dim, kernel_size=1, stride=1)
        elif patch_embed_type == 'dte_split_add':
            self.proj_depth = nn.Conv2d(in_chans // 2, embed_dim, kernel_size=patch_size, stride=patch_size)
            self.proj_event = nn.Conv2d(in_chans // 2, embed_dim, kernel_size=patch_size, stride=patch_size)
            self.proj_thermal = nn.Conv2d(in_chans // 2, embed_dim, kernel_size=patch_size, stride=patch_size)
        elif patch_embed_type == 'dte_one_residual_fusion' or patch_embed_type == 'dte_all_residual_fusion':
            self.proj_dte = nn.Conv2d(in_chans // 2, embed_dim, kernel_size=patch_size, stride=patch_size)
            self.fuse_proj = nn.Conv2d(embed_dim * 2, embed_dim, kernel_size=1, stride=1)
        elif patch_embed_type == 'dte_one_add' or patch_embed_type == 'dte_all_add':
            self.proj_dte = nn.Conv2d(in_chans // 2, embed_dim, kernel_size=patch_size, stride=patch_size)
        self.patch_embed_type = patch_embed_type
        self.norm = norm_layer(embed_dim) if norm_layer else nn.Identity()
        raise NotImplementedError(
            "Direct patch-embedding construction lacks the original RGB projection setup. "
            "Use PatchEmbedNoSizeCheck.build(backbone.patch_embed, patch_embed_type)."
        )

    def forward(self, x, tasks):
        if tasks is None:
            tasks = torch.zeros(x.shape[0], dtype=torch.long, device=x.device)

        B, C, H, W = x.shape
        assert H % self.patch_size[0] == 0, f"Input height ({H}) should be divisible by patch size ({self.patch_size[0]})."
        assert W % self.patch_size[1] == 0, f"Input width ({W}) should be divisible by patch size ({self.patch_size[1]})."
        x_rgb = x[:, :3, ...]
        x_dte = x[:, 3:, ...]
        rgb_feat = self.proj(x_rgb)

        if 'dte_split' in self.patch_embed_type:
            depth_task = tasks == 3
            thermal_task = tasks == 1
            event_task = tasks == 2
            rgb_task = tasks == 0

            rgb_imgs = x_dte[rgb_task]
            depth_imgs = x_dte[depth_task]
            depth_feat = self.proj_depth(depth_imgs)
            event_imgs = x_dte[event_task]
            event_feat = self.proj_event(event_imgs)
            thermal_imgs = x_dte[thermal_task]
            thermal_feat = self.proj_thermal(thermal_imgs)

            dte_feature = torch.empty_like(rgb_feat)
            dte_feature[depth_task] = depth_feat
            dte_feature[event_task] = event_feat
            dte_feature[thermal_task] = thermal_feat
            dte_feature[rgb_task] = rgb_feat[rgb_task]
        elif 'dte_one' in self.patch_embed_type:
            rgb_task = tasks == 0
            rgb_imgs = x_dte[rgb_task]
            dte_imgs = x_dte[~rgb_task]
            dte_feat = self.proj_dte(dte_imgs)
            dte_feature = torch.empty_like(rgb_feat)
            dte_feature[~rgb_task] = dte_feat
            dte_feature[rgb_task] = rgb_feat[rgb_task]
        elif 'dte_all' in self.patch_embed_type:
            dte_feature = self.proj_dte(x_dte)

        if 'residual_fusion' in self.patch_embed_type:
            x = torch.cat([rgb_feat, dte_feature], dim=1)
            x = self.fuse_proj(x) + rgb_feat
        elif 'add' in self.patch_embed_type:
            x = rgb_feat + dte_feature
        x = x.flatten(2).transpose(1, 2)  # BCHW -> BNC
        x = self.norm(x)
        return x

    @classmethod
    def build(cls, module: nn.Module, patch_embed_type: str):
        new_module = cls.__new__(cls)
        nn.Module.__init__(new_module)
        new_module.patch_size = module.proj.kernel_size
        assert new_module.patch_size == module.proj.stride
        new_module.proj = module.proj
        if patch_embed_type == 'dte_split_residual_fusion':
            new_module.proj_depth = copy.deepcopy(module.proj)
            for param in new_module.proj_depth.parameters():
                param.requires_grad = True
            new_module.proj_event = copy.deepcopy(module.proj)
            for param in new_module.proj_event.parameters():
                param.requires_grad = True
            new_module.proj_thermal = copy.deepcopy(module.proj)
            for param in new_module.proj_thermal.parameters():
                param.requires_grad = True
            new_module.norm = getattr(module, 'norm', nn.Identity())
            new_module.fuse_proj = nn.Conv2d(module.proj.out_channels * 2, module.proj.out_channels, kernel_size=1, stride=1)
            nn.init.constant_(new_module.fuse_proj.weight, 0)
            nn.init.constant_(new_module.fuse_proj.bias, 0)
        elif patch_embed_type == 'dte_split_add':
            new_module.proj_depth = copy.deepcopy(module.proj)
            for param in new_module.proj_depth.parameters():
                param.requires_grad = True
            new_module.proj_event = copy.deepcopy(module.proj)
            for param in new_module.proj_event.parameters():
                param.requires_grad = True
            new_module.proj_thermal = copy.deepcopy(module.proj)
            for param in new_module.proj_thermal.parameters():
                param.requires_grad = True
            new_module.norm = getattr(module, 'norm', nn.Identity())
        elif patch_embed_type == 'dte_one_residual_fusion' or patch_embed_type == 'dte_all_residual_fusion':
            new_module.proj_dte = copy.deepcopy(module.proj)
            for param in new_module.proj_dte.parameters():
                param.requires_grad = True
            new_module.norm = getattr(module, 'norm', nn.Identity())
            new_module.fuse_proj = nn.Conv2d(module.proj.out_channels * 2, module.proj.out_channels, kernel_size=1, stride=1)
            nn.init.constant_(new_module.fuse_proj.weight, 0)
            nn.init.constant_(new_module.fuse_proj.bias, 0)
        elif patch_embed_type == 'dte_one_add' or patch_embed_type == 'dte_all_add':
            new_module.proj_dte = copy.deepcopy(module.proj)
            for param in new_module.proj_dte.parameters():
                param.requires_grad = True
            new_module.norm = getattr(module, 'norm', nn.Identity())
        new_module.patch_embed_type = patch_embed_type
        return new_module
