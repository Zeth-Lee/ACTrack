import copy
import math
from itertools import chain
from typing import Tuple, Sequence, Optional, Union

import torch
import torch.nn as nn

from timm.models.vision_transformer import VisionTransformer

from .vitdet import get_abs_pos
from .modules.patch_embed import PatchEmbedNoSizeCheck
from .modules.block import ChunkedCausalBlock_StaticRoutedLoRAExpert
from .modules.head import MlpAnchorFreeHead, Mlp


class ACTrackEM(nn.Module):
    def __init__(self, vit: nn.Module,
                 patch_size: int,
                 template_size: Tuple[int, int],
                 search_region_sizes: Tuple[Tuple[int, int], ...],
                 with_cls_token: bool, with_reg_token: bool,
                 stream_specific_expert_trainable_bits: Tuple[bool, ...],
                 lora_rank: int,
                 lora_alpha: float,
                 lora_dropout: float,
                 enable_flash_attn: bool,
                 task_num: int,
                 patch_embed_type: str,
                 num_aux_templates: int = 0):
        super().__init__()
        self.template_size = template_size
        self.search_region_sizes = search_region_sizes
        self.num_aux_templates = int(num_aux_templates)
        num_search_regions = len(search_region_sizes)

        if not isinstance(vit, VisionTransformer):
            if with_reg_token:
                raise ValueError('with_reg_token=True requires a timm VisionTransformer backbone')
            if with_cls_token and not hasattr(vit, 'cls_token'):
                raise ValueError('with_cls_token=True requires a backbone with cls_token')
        for param in vit.parameters():
            param.requires_grad = False

        self.patch_embed = PatchEmbedNoSizeCheck.build(vit.patch_embed, patch_embed_type)
        linear_layer_num_replica = 1 + num_search_regions
        assert len(stream_specific_expert_trainable_bits) == linear_layer_num_replica
        self.blocks = nn.ModuleList(ChunkedCausalBlock_StaticRoutedLoRAExpert.copy_from_std_block(
                                    block, linear_layer_num_replica,
                                    lora_rank, lora_alpha, lora_dropout,
                                    stream_specific_expert_trainable_bits,
                                    enable_flash_attn)
                                    for block in vit.blocks)
        self.embed_dim = getattr(vit, 'embed_dim', None)
        if self.embed_dim is None:
            if hasattr(vit, 'pos_embed') and vit.pos_embed is not None:
                self.embed_dim = vit.pos_embed.shape[-1]
            else:
                self.embed_dim = vit.patch_embed.proj.out_channels
        self.pos_drop = getattr(vit, 'pos_drop', nn.Identity())
        self.norm_pre = getattr(vit, 'norm_pre', getattr(vit, 'ln_pre', nn.Identity()))
        self.grid_size = getattr(vit.patch_embed, 'grid_size', None)
        if self.grid_size is None:
            num_prefix_tokens = getattr(vit, 'num_prefix_tokens', 1 if getattr(vit, 'pos_embed', None) is not None else 0)
            no_embed_class = getattr(vit, 'no_embed_class', False)
            if getattr(vit, 'pos_embed', None) is None:
                raise ValueError('backbone must provide pos_embed or patch_embed.grid_size')
            num_positions = vit.pos_embed.shape[1]
            num_patches = num_positions if no_embed_class else num_positions - num_prefix_tokens
            grid = int(math.sqrt(num_patches))
            self.grid_size = (grid, grid)
        backbone_patch = getattr(vit.patch_embed, 'patch_size', None)
        if backbone_patch is None:
            backbone_patch = vit.patch_embed.proj.kernel_size
        assert backbone_patch[0] == patch_size and backbone_patch[1] == patch_size
        self.patch_size = patch_size

        self.pos_embed = nn.Parameter(torch.empty(1, self.grid_size[0] * self.grid_size[1], self.embed_dim))
        num_prefix_tokens = getattr(vit, 'num_prefix_tokens', 1 if getattr(vit, 'pos_embed', None) is not None else 0)
        no_embed_class = getattr(vit, 'no_embed_class', False)
        start = 0 if no_embed_class else num_prefix_tokens
        self.pos_embed.data.copy_(vit.pos_embed.data[:, start:, :])
        self.pos_embed.requires_grad = False

        self.template_token_type_embed = nn.Parameter(torch.empty(2, self.embed_dim))
        nn.init.normal_(self.template_token_type_embed, std=1.e-6)
        if not stream_specific_expert_trainable_bits[0]:
            self.template_token_type_embed.requires_grad = False
            for param in self.patch_embed.parameters():
                param.requires_grad = False

        # not necessary, to be removed in LoRATv3
        self.search_region_token_type_embed = nn.ParameterList(tuple(nn.Parameter(torch.empty(1, self.embed_dim)) for _ in range(num_search_regions)))
        for i in range(num_search_regions):
            nn.init.normal_(self.search_region_token_type_embed[i], std=1.e-6)

        self.cls_token = getattr(vit, 'cls_token', None) if with_cls_token else None
        if hasattr(vit, 'cls_token') and vit.cls_token is not None:
            self.fake_nlp_token = vit.cls_token
        else:
            self.fake_nlp_token = nn.Parameter(torch.zeros(1, 1, self.embed_dim), requires_grad=True)
        if getattr(vit, 'no_embed_class', False) or not getattr(vit, 'has_class_token', False) or not with_cls_token:
            self.cls_token_pos_embed = None
        else:
            self.cls_token_pos_embed = nn.Parameter(vit.pos_embed[:, 0:1, :])
            self.cls_token_pos_embed.requires_grad = True

        self.num_reg_tokens = getattr(vit, 'num_reg_tokens', 0)
        self.reg_token = getattr(vit, 'reg_token', None) if with_reg_token else None
        if getattr(vit, 'no_embed_class', False) or self.num_reg_tokens == 0 or not with_reg_token:
            self.reg_token_pos_embed = None
        else:
            self.reg_token_pos_embed = nn.Parameter(torch.empty(1, self.num_reg_tokens, self.embed_dim))
            has_class_token = int(getattr(vit, 'has_class_token', False))
            self.reg_token_pos_embed.data.copy_(vit.pos_embed[:, has_class_token: self.num_reg_tokens + has_class_token, :])
            self.reg_token_pos_embed.requires_grad = False

        vit_norm = getattr(vit, 'norm', nn.Identity())
        self.norms = nn.ModuleList(copy.deepcopy(vit_norm) for _ in range(num_search_regions))
        self.heads = nn.ModuleList(MlpAnchorFreeHead(self.embed_dim) for _ in range(num_search_regions))
        self.task_head = Mlp(in_features=self.embed_dim, out_features=task_num, num_layers=3)
        self.nlp_proj = Mlp(in_features=4096, out_features=self.embed_dim, num_layers=3)
        for i, (token_type_embed, norm, head, trainable) in enumerate(zip(self.search_region_token_type_embed, self.norms, self.heads, stream_specific_expert_trainable_bits[1:])):
            if not trainable:
                token_type_embed.requires_grad = False
                for param in chain(norm.parameters(), head.parameters()):
                    param.requires_grad = False
        self.enable_flash_attn = enable_flash_attn
        self._use_sam3_abs_pos = bool(getattr(vit, "use_abs_pos", False)) and hasattr(vit, "tile_abs_pos") and hasattr(vit, "pretrain_use_cls_token")
        self._sam3_tile_abs_pos = bool(getattr(vit, "tile_abs_pos", False))
        if not self.enable_flash_attn:
            z_W, z_H = self._get_template_feat_size()
            chunk_hw = [(z_H, z_W)] * (1 + self.num_aux_templates)
            for i in range(len(self.search_region_sizes)):
                x_W, x_H = self._get_search_region_feat_size(i)
                chunk_hw.append((x_H, x_W))
            chunk_hw = tuple(chunk_hw)
            chunk0_prefix_len = int(self._get_number_of_prefix_tokens())
            for blk in self.blocks:
                if hasattr(blk, "attn"):
                    setattr(blk.attn, "chunk_hw", chunk_hw)
                    setattr(blk.attn, "chunk0_prefix_len", chunk0_prefix_len)

    def forward(self, action: str, *args, **kwargs):
        if action == 'init':
            return self._init(*args, **kwargs)
        elif action == 'update_template':
            return self._update_template(*args, **kwargs)
        elif action == 'update':
            return self._track(*args, **kwargs, prefill_only=True)
        elif action == 'track':
            return self._track(*args, **kwargs, prefill_only=False)
        else:
            raise ValueError(f'Unknown action: {action}')

    def _encode_nlp_to_token(self, nlp: Optional[torch.Tensor], batch_size: int,
                             device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        if nlp is None:
            return self.fake_nlp_token.to(device=device, dtype=dtype).expand(batch_size, 1, -1)

        if nlp.ndim == 1:
            nlp = nlp.unsqueeze(0)
        nlp = nlp.to(device=device, dtype=dtype)

        nlp_mask = nlp.sum(dim=1) == 0
        nlp_feat = torch.empty(batch_size, 1, self.embed_dim, device=device, dtype=dtype)
        if torch.any(~nlp_mask):
            nlp_feat_valid = self.nlp_proj(nlp[~nlp_mask]).unsqueeze(1).to(dtype)
            nlp_feat[~nlp_mask] = nlp_feat_valid
        nlp_feat[nlp_mask] = self.fake_nlp_token.to(device=device, dtype=dtype)
        return nlp_feat

    def _init(self, z: Union[torch.Tensor, Sequence[torch.Tensor]], z_feat_masks: Union[torch.Tensor, Sequence[torch.Tensor]],
              kv_caches: Sequence[Tuple[torch.Tensor, torch.Tensor]],
              kv_cache_batch_idx: torch.Tensor, tasks: torch.Tensor,
              nlp: Optional[torch.Tensor] = None):
        if isinstance(z, (tuple, list)):
            z_list = z
            z0 = z_list[0]
        else:
            z_list = (z,)
            z0 = z

        if isinstance(z_feat_masks, (tuple, list)):
            z_feat_masks_list = z_feat_masks
            z_feat_mask0 = z_feat_masks_list[0]
        else:
            z_feat_masks_list = (z_feat_masks,)
            z_feat_mask0 = z_feat_masks

        z_feat = self._z_feat(z0, z_feat_mask0, tasks)
        nlp_feat = self._encode_nlp_to_token(nlp, z_feat.shape[0], z_feat.device, z_feat.dtype)
        tokens = self._get_prefix_tokens(z_feat.shape[0])
        tokens.insert(0, nlp_feat)
        tokens.append(z_feat)
        tokens = torch.cat(tokens, dim=1)

        for i in range(len(self.blocks)):
            tokens = self.blocks[i].forward_inference(tokens, 0, 0, kv_caches[i], 0, kv_cache_batch_idx,
                                                     update_kv_cache_only=i == len(self.blocks) - 1)

        if self.num_aux_templates <= 0:
            return

        token_chunk_sizes = self._get_token_chunk_sizes()
        for aux_index in range(self.num_aux_templates):
            if 1 + aux_index < len(z_list):
                aux_z = z_list[1 + aux_index]
                aux_z_feat_mask = z_feat_masks_list[1 + aux_index] if 1 + aux_index < len(z_feat_masks_list) else z_feat_mask0
            else:
                aux_z = z0
                aux_z_feat_mask = z_feat_mask0
            aux_feat = self._z_feat(aux_z, aux_z_feat_mask, tasks)
            chunk_index = 1 + aux_index
            kv_cache_seqlen = sum(token_chunk_sizes[:chunk_index])
            for i in range(len(self.blocks)):
                aux_feat = self.blocks[i].forward_inference(aux_feat, chunk_index, 1, kv_caches[i], kv_cache_seqlen,
                                                            kv_cache_batch_idx,
                                                            update_kv_cache_only=i == len(self.blocks) - 1)

    def _track(self, index: int, x: torch.Tensor,
               kv_caches: Sequence[Tuple[torch.Tensor, torch.Tensor]],
               kv_cache_batch_idx: torch.Tensor, tasks: torch.Tensor, prefill_only: bool,
               x_feat_mask: Optional[torch.Tensor] = None):
        if isinstance(index, torch.Tensor):
            index = index.item()
        chunk_index = 1 + self.num_aux_templates + index
        kv_cache_seqlen = sum(self._get_token_chunk_sizes()[:chunk_index])

        x_feat = self._x_feat(x, index, tasks, x_feat_mask)
        N, L, _ = x_feat.shape
        expert_index = len(self.search_region_sizes)
        for i in range(len(self.blocks)):
            x_feat = self.blocks[i].forward_inference(x_feat, chunk_index, expert_index, kv_caches[i], kv_cache_seqlen, kv_cache_batch_idx,
                                                      update_kv_cache_only=i == len(self.blocks) - 1 and prefill_only)
        if prefill_only:
            return None

        x_feat = self.norms[index](x_feat)
        x_W, x_H = self._get_search_region_feat_size(index)
        return self.heads[index](x_feat.reshape(N, x_H, x_W, -1))

    def _update_template(self, template_index: int, z: torch.Tensor, z_feat_mask: torch.Tensor,
                         kv_caches: Sequence[Tuple[torch.Tensor, torch.Tensor]],
                         kv_cache_batch_idx: torch.Tensor, tasks: torch.Tensor):
        if self.num_aux_templates <= 0:
            return None
        if isinstance(template_index, torch.Tensor):
            template_index = int(template_index.item())
        if template_index < 0 or template_index >= self.num_aux_templates:
            raise ValueError(f"template_index must be in [0, {self.num_aux_templates - 1}], got {template_index}")

        z_feat = self._z_feat(z, z_feat_mask, tasks)
        chunk_index = 1 + template_index
        kv_cache_seqlen = sum(self._get_token_chunk_sizes()[:chunk_index])
        for i in range(len(self.blocks)):
            z_feat = self.blocks[i].forward_inference(z_feat, chunk_index, 1, kv_caches[i], kv_cache_seqlen, kv_cache_batch_idx,
                                                      update_kv_cache_only=i == len(self.blocks) - 1)
        return None

    def _z_feat(self, z: torch.Tensor, z_feat_mask: torch.Tensor, tasks: torch.Tensor = None):
        z = self.patch_embed(z, tasks)
        z_W, z_H = self._get_template_feat_size()
        if self._use_sam3_abs_pos:
            z_pos = get_abs_pos(self.pos_embed, has_cls_token=False, hw=(z_H, z_W), tiling=self._sam3_tile_abs_pos)
            z = z + z_pos.reshape(1, z_H * z_W, self.embed_dim)
        else:
            z = z + self.pos_embed.reshape(1, self.grid_size[0], self.grid_size[1], self.embed_dim)[:, : z_H, : z_W, :].reshape(1, z_H * z_W, self.embed_dim)
        z = self.pos_drop(z)
        z = self.norm_pre(z)
        z = z + self.template_token_type_embed[z_feat_mask.flatten(1)]
        return z

    def _x_feat(self, x: torch.Tensor, index: int, tasks: torch.Tensor = None, x_feat_mask: torch.Tensor = None):
        N = x.shape[0]
        x = self.patch_embed(x, tasks)
        x_W, x_H = self._get_search_region_feat_size(index)
        if self._use_sam3_abs_pos:
            x_pos = get_abs_pos(self.pos_embed, has_cls_token=False, hw=(x_H, x_W), tiling=self._sam3_tile_abs_pos)
            x = x + x_pos.reshape(1, x_H * x_W, self.embed_dim)
        else:
            x = x + self.pos_embed.reshape(1, self.grid_size[0], self.grid_size[1], self.embed_dim)[:, : x_H, : x_W, :].reshape(1, x_H * x_W, self.embed_dim)
        x = self.pos_drop(x)
        x = self.norm_pre(x)
        x = x + self.search_region_token_type_embed[index].unsqueeze(0).expand(N, x_H * x_W, -1)
        if x_feat_mask is not None:
            x = x + self.template_token_type_embed[x_feat_mask.flatten(1)]
        return x

    def get_kv_cache_shapes(self, batch_size) -> Sequence[Sequence[int]]:
        depth = len(self.blocks)
        attn = self.blocks[0].attn
        num_heads = attn.num_heads
        head_dim = attn.head_dim
        num_tokens = sum(self._get_token_chunk_sizes())
        if self.enable_flash_attn:
            return tuple((batch_size, num_tokens, num_heads, head_dim) for _ in range(depth))
        else:
            return tuple((batch_size, num_heads, num_tokens, head_dim) for _ in range(depth))

    def _get_prefix_tokens(self, batch_size: int):
        tokens = []
        num_prefix_tokens = 0
        if self.cls_token is not None:
            tokens.append((self.cls_token + self.cls_token_pos_embed if self.cls_token_pos_embed is not None else self.cls_token).repeat(batch_size, 1, 1))
            num_prefix_tokens += 1
        if self.reg_token is not None:
            tokens.append((self.reg_token + self.reg_token_pos_embed if self.reg_token_pos_embed is not None else self.reg_token).repeat(batch_size, 1, 1))
            num_prefix_tokens += self.num_reg_tokens
        return tokens

    def _get_number_of_prefix_tokens(self):
        num_prefix_tokens = 1
        if self.cls_token is not None:
            num_prefix_tokens += 1
        if self.reg_token is not None:
            num_prefix_tokens += self.num_reg_tokens
        return num_prefix_tokens

    def _get_token_chunk_sizes(self):
        z_token_len = math.prod(self._get_template_feat_size())
        token_chunk_sizes = [self._get_number_of_prefix_tokens() + z_token_len]
        if self.num_aux_templates > 0:
            token_chunk_sizes.extend([z_token_len] * self.num_aux_templates)
        for i in range(len(self.search_region_sizes)):
            token_chunk_sizes.append(math.prod(self._get_search_region_feat_size(i)))
        return token_chunk_sizes

    def _get_template_feat_size(self):
        return self.template_size[0] // self.patch_size, self.template_size[1] // self.patch_size

    def _get_search_region_feat_size(self, index: int):
        return self.search_region_sizes[index][0] // self.patch_size, self.search_region_sizes[index][1] // self.patch_size
