# Adapted from LoRATv2 to use the bundled SAM3 image trunk.
from typing import Tuple, Sequence, Optional
import torch
import torch.nn as nn
import torch.nn.functional as F

from timm.models.vision_transformer import Attention

from .lora import build_qkv_linear_layer_replica_with_lora_adapter, build_linear_layer_replica_with_lora_adapter


def _make_prefix_rope_freqs(prefix_len: int, half_head_dim: int, device: torch.device) -> torch.Tensor:
    if prefix_len <= 0:
        return None
    t = torch.zeros(half_head_dim, dtype=torch.float32, device=device)
    return torch.polar(torch.ones_like(t), t)[None, :].expand(prefix_len, -1)


class ChunkedCausalAttention_StaticRoutedLoRAExpert(nn.Module):
    def __init__(
            self,
            dim: int,
            expert_num_replica: int,
            lora_rank: int,
            lora_alpha: float,
            lora_dropout: float,
            lora_enable_bits: Tuple[bool, ...],
            num_heads: int = 8,
            qkv_bias: bool = False,
            qk_norm: bool = False,
            attn_drop: float = 0.,
            proj_drop: float = 0.,
            norm_layer: nn.Module = nn.LayerNorm,
            fused_attn: bool = True
    ) -> None:
        super().__init__()
        assert dim % num_heads == 0, 'dim should be divisible by num_heads'
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.fused_attn = fused_attn
        self.use_rope = False
        self.rope_theta = 10000.0
        self.rope_pt_size = None
        self.rope_interp = False
        self.window_size = 0
        self.chunk_hw = None
        self.chunk0_prefix_len = 0
        self._rope_freqs_cache = {}

        self.qkv = build_qkv_linear_layer_replica_with_lora_adapter(nn.Linear(dim, dim * 3, bias=qkv_bias),
                                                                    expert_num_replica,
                                                                    lora_rank, lora_alpha,
                                                                    lora_dropout, lora_enable_bits)
        self.q_norm = norm_layer(self.head_dim) if qk_norm else nn.Identity()
        self.k_norm = norm_layer(self.head_dim) if qk_norm else nn.Identity()
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = build_linear_layer_replica_with_lora_adapter(nn.Linear(dim, dim, bias=qkv_bias),
                                                                 expert_num_replica,
                                                                 lora_rank, lora_alpha,
                                                                 lora_dropout, lora_enable_bits)
        self.proj_drop = nn.Dropout(proj_drop)

    def _get_rope_freqs(self, chunk_index: int, hw: Tuple[int, int], prefix_len: int, device: torch.device) -> torch.Tensor:
        half_head_dim = self.head_dim // 2
        H, W = hw
        key = (H, W, prefix_len, device.type, device.index, self.rope_theta, self.rope_pt_size, self.rope_interp)
        cached = self._rope_freqs_cache.get(key, None)
        if cached is None or cached.device != device:
            from ..vitdet import compute_axial_cis

            scale_pos = 1.0
            if self.rope_interp and self.rope_pt_size is not None and H > 0:
                scale_pos = self.rope_pt_size[0] / H

            freqs_cis = compute_axial_cis(
                dim=self.head_dim,
                end_x=H,
                end_y=W,
                theta=self.rope_theta,
                scale_pos=scale_pos,
            ).to(device=device)
            if prefix_len > 0:
                prefix_freqs = _make_prefix_rope_freqs(prefix_len, half_head_dim, device)
                freqs_cis = torch.cat([prefix_freqs, freqs_cis], dim=0)
            self._rope_freqs_cache[key] = freqs_cis
            return freqs_cis
        return cached

    def _apply_rope(self, q: torch.Tensor, k: torch.Tensor, freqs_cis: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        from ..vitdet import apply_rotary_enc

        return apply_rotary_enc(q, k, freqs_cis=freqs_cis)

    def _forward_window_single_chunk(self, x: torch.Tensor, chunk_index: int, expert_index: int) -> torch.Tensor:
        from ..vitdet import window_partition, window_unpartition

        B, N, C = x.shape
        prefix_len = int(self.chunk0_prefix_len) if chunk_index == 0 else 0
        if prefix_len > 0:
            prefix = x[:, :prefix_len]
            vision = x[:, prefix_len:]
        else:
            prefix = None
            vision = x

        if self.chunk_hw is None:
            raise ValueError("chunk_hw must be set for window attention mode")
        H, W = self.chunk_hw[chunk_index]
        if vision.shape[1] != H * W:
            raise ValueError(f"Chunk {chunk_index} expects {H*W} vision tokens, got {vision.shape[1]}")

        vision = vision.reshape(B, H, W, C)
        vision, pad_hw = window_partition(vision, self.window_size)
        BnW, wsH, wsW, _ = vision.shape
        vision = vision.reshape(BnW, wsH * wsW, C)

        qkv = self.qkv[expert_index](vision).reshape(BnW, wsH * wsW, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        q, k = self.q_norm(q), self.k_norm(k)
        if self.use_rope:
            freqs_cis = self._get_rope_freqs(chunk_index, (wsH, wsW), 0, vision.device)
            q, k = self._apply_rope(q, k, freqs_cis)

        x_attn = F.scaled_dot_product_attention(
            q, k, v,
            dropout_p=self.attn_drop.p if self.training else 0.,
        )
        x_attn = x_attn.transpose(1, 2).reshape(BnW, wsH * wsW, C)
        x_attn = self.proj[expert_index](x_attn)
        x_attn = self.proj_drop(x_attn)

        x_attn = x_attn.reshape(BnW, wsH, wsW, C)
        vision = window_unpartition(x_attn, self.window_size, pad_hw, (H, W)).reshape(B, H * W, C)
        if prefix is not None:
            return torch.cat([prefix, vision], dim=1)
        return vision

    def forward(self, x: torch.Tensor, expert_indices: Sequence[int] | int, chunk_sizes: Sequence[int],
                past_k: Optional[torch.Tensor] = None, past_v: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.window_size > 0:
            x_chunks = x.split(chunk_sizes, dim=1)
            x_out = []
            for i in range(len(chunk_sizes)):
                this_i_expert = expert_indices if isinstance(expert_indices, int) else expert_indices[i]
                x_out.append(self._forward_window_single_chunk(x_chunks[i], i, this_i_expert))
            return torch.cat(x_out, dim=1), past_k, past_v

        x_chunks = x.split(chunk_sizes, dim=1)
        last_k = past_k
        last_v = past_v
        x_out = []
        for i in range(len(chunk_sizes)):
            x = x_chunks[i]
            B, N, C = x.shape
            this_i_expert = expert_indices if isinstance(expert_indices, int) else expert_indices[i]
            qkv = self.qkv[this_i_expert](x).reshape(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
            q, k, v = qkv.unbind(0)
            q, k = self.q_norm(q), self.k_norm(k)
            if self.use_rope:
                if self.chunk_hw is None:
                    raise ValueError("chunk_hw must be set when use_rope=True")
                prefix_len = int(self.chunk0_prefix_len) if i == 0 else 0
                freqs_cis = self._get_rope_freqs(i, self.chunk_hw[i], prefix_len, x.device)
                if freqs_cis.shape[0] != N:
                    raise ValueError(f"Rope freqs length {freqs_cis.shape[0]} != chunk token length {N}")
                q, k = self._apply_rope(q, k, freqs_cis)
            if last_k is not None:
                k = torch.cat([last_k, k], dim=-2)
                v = torch.cat([last_v, v], dim=-2)

            last_k = k
            last_v = v

            if self.fused_attn:
                x = F.scaled_dot_product_attention(
                    q, k, v,
                    dropout_p=self.attn_drop.p if self.training else 0.,
                )
            else:
                q_chunk = q * self.scale
                attn = q_chunk @ k.transpose(-2, -1)
                attn = attn.softmax(dim=-1)
                attn = self.attn_drop(attn)
                x = attn @ v

            x = x.transpose(1, 2).reshape(B, N, C)
            x = self.proj[this_i_expert](x)
            x = self.proj_drop(x)
            x_out.append(x)
        return torch.cat(x_out, dim=1), last_k, last_v

    def forward_inference(self,
                          x: torch.Tensor, chunk_index: int, expert_index: int,
                          kv_cache: Tuple[torch.Tensor, torch.Tensor],
                          kv_cache_seqlen: int,
                          kv_cache_batch_idx: torch.Tensor,
                          update_kv_cache_only = False):
        assert kv_cache_seqlen >= 0
        if self.window_size > 0:
            if update_kv_cache_only:
                return None
            return self._forward_window_single_chunk(x, chunk_index, expert_index)

        B, N, C = x.shape
        if update_kv_cache_only:
            dim = self.qkv[expert_index].weight.shape[1]
            kv_weight = self.qkv[expert_index].weight[dim:]
            kv_bias = self.qkv[expert_index].bias[dim:] if self.qkv[expert_index].bias is not None else None
            kv = F.linear(x, kv_weight, kv_bias).reshape(B, N, 2, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
            new_k, new_v = kv.unbind(0)
            new_k = self.k_norm(new_k)
            if self.use_rope:
                if self.chunk_hw is None:
                    raise ValueError("chunk_hw must be set when use_rope=True")
                prefix_len = int(self.chunk0_prefix_len) if chunk_index == 0 else 0
                freqs_cis = self._get_rope_freqs(chunk_index, self.chunk_hw[chunk_index], prefix_len, x.device)
                if freqs_cis.shape[0] != N:
                    raise ValueError(f"Rope freqs length {freqs_cis.shape[0]} != chunk token length {N}")
                new_k = self._apply_rope(torch.zeros_like(new_k), new_k, freqs_cis)[1]

            k_cache, v_cache = kv_cache

            k_cache[kv_cache_batch_idx, :, kv_cache_seqlen: kv_cache_seqlen + N] = new_k
            v_cache[kv_cache_batch_idx, :, kv_cache_seqlen: kv_cache_seqlen + N] = new_v

            return None

        qkv = self.qkv[expert_index](x).reshape(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, new_k, new_v = qkv.unbind(0)  # B, num_heads, N, head_dim
        q, new_k = self.q_norm(q), self.k_norm(new_k)
        if self.use_rope:
            if self.chunk_hw is None:
                raise ValueError("chunk_hw must be set when use_rope=True")
            prefix_len = int(self.chunk0_prefix_len) if chunk_index == 0 else 0
            freqs_cis = self._get_rope_freqs(chunk_index, self.chunk_hw[chunk_index], prefix_len, x.device)
            if freqs_cis.shape[0] != N:
                raise ValueError(f"Rope freqs length {freqs_cis.shape[0]} != chunk token length {N}")
            q, new_k = self._apply_rope(q, new_k, freqs_cis)

        k_cache, v_cache = kv_cache

        k_cache[kv_cache_batch_idx, :, kv_cache_seqlen: kv_cache_seqlen + N] = new_k
        if kv_cache_seqlen > 0:
            k = k_cache[kv_cache_batch_idx, :, :kv_cache_seqlen + N]
        else:
            k = new_k
        v_cache[kv_cache_batch_idx, :, kv_cache_seqlen: kv_cache_seqlen + N] = new_v
        if kv_cache_seqlen > 0:
            v = v_cache[kv_cache_batch_idx, :, :kv_cache_seqlen + N]
        else:
            v = new_v

        if self.fused_attn:
            x = F.scaled_dot_product_attention(
                q, k, v,
                dropout_p=self.attn_drop.p if self.training else 0.,
            )
        else:
            q = q * self.scale
            attn = q @ k.transpose(-2, -1)
            attn = attn.softmax(dim=-1)
            attn = self.attn_drop(attn)
            x = attn @ v

        x = x.transpose(1, 2).reshape(B, N, C)
        x = self.proj[expert_index](x)
        x = self.proj_drop(x)
        return x

    @staticmethod
    def copy_from_std_attn(other: Attention,
                           expert_num_replica: int,
                           lora_rank: int,
                           lora_alpha: float,
                           lora_dropout: float,
                           lora_enable_bits: Tuple[bool, ...]):
        attn = ChunkedCausalAttention_StaticRoutedLoRAExpert.__new__(ChunkedCausalAttention_StaticRoutedLoRAExpert)
        nn.Module.__init__(attn)
        attn.num_heads = other.num_heads
        attn.head_dim = getattr(other, 'head_dim', None)
        if attn.head_dim is None:
            dim = other.qkv.weight.shape[1]
            attn.head_dim = dim // attn.num_heads
        attn.qkv = build_qkv_linear_layer_replica_with_lora_adapter(other.qkv,
                                                                    expert_num_replica,
                                                                    lora_rank,
                                                                    lora_alpha,
                                                                    lora_dropout,
                                                                    lora_enable_bits)
        attn.q_norm = getattr(other, 'q_norm', nn.Identity())
        attn.k_norm = getattr(other, 'k_norm', nn.Identity())
        attn.proj = build_linear_layer_replica_with_lora_adapter(other.proj,
                                                                 expert_num_replica,
                                                                 lora_rank,
                                                                 lora_alpha,
                                                                 lora_dropout,
                                                                 lora_enable_bits)
        attn.fused_attn = getattr(other, 'fused_attn', True)
        attn.attn_drop = getattr(other, 'attn_drop', nn.Dropout(0.))
        attn.proj_drop = getattr(other, 'proj_drop', nn.Dropout(0.))
        attn.scale = getattr(other, 'scale', attn.head_dim ** -0.5)
        attn.use_rope = bool(getattr(other, 'use_rope', False))
        attn.rope_theta = float(getattr(other, 'rope_theta', 10000.0))
        attn.rope_pt_size = getattr(other, 'rope_pt_size', None)
        attn.rope_interp = bool(getattr(other, 'rope_interp', False))
        attn.window_size = 0
        attn.chunk_hw = None
        attn.chunk0_prefix_len = 0
        attn._rope_freqs_cache = {}
        return attn
