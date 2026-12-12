"""CLASP/GroundingDINO BiFormer, implemented with stock PyTorch.

The module follows Grounded-3D-LLM's ``groundingdino.py``.  The only
intentional adaptation is that ``d_model`` is configurable (256 for
CompetitorFormer instead of Mask3D's 128).
"""
from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def text_sine_position(position_ids: torch.Tensor, d_model: int) -> torch.Tensor:
    """GroundingDINO sine position embedding for scalar token positions."""
    dim_t = torch.arange(d_model, dtype=torch.float32, device=position_ids.device)
    dim_t = 10000 ** (2 * torch.div(dim_t, 2, rounding_mode="floor") / d_model)
    value = position_ids[..., None].float() * (2 * math.pi) / dim_t
    return torch.stack((value[..., 0::2].sin(), value[..., 1::2].cos()), dim=-1).flatten(-2)


class BiMultiHeadAttention(nn.Module):
    """Exact bidirectional attention equations used by GroundingDINO."""

    def __init__(self, d_model: int, embed_dim: int, num_heads: int, dropout: float):
        super().__init__()
        if embed_dim % num_heads:
            raise ValueError("embed_dim must be divisible by num_heads")
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.dropout = dropout
        self.v_proj = nn.Linear(d_model, embed_dim)
        self.l_proj = nn.Linear(d_model, embed_dim)
        self.values_v_proj = nn.Linear(d_model, embed_dim)
        self.values_l_proj = nn.Linear(d_model, embed_dim)
        self.out_v_proj = nn.Linear(embed_dim, d_model)
        self.out_l_proj = nn.Linear(embed_dim, d_model)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        for layer in (
            self.v_proj, self.l_proj, self.values_v_proj, self.values_l_proj,
            self.out_v_proj, self.out_l_proj,
        ):
            nn.init.xavier_uniform_(layer.weight)
            nn.init.zeros_(layer.bias)

    def _shape(self, tensor: torch.Tensor, batch: int) -> torch.Tensor:
        return tensor.view(batch, -1, self.num_heads, self.head_dim).transpose(1, 2).contiguous()

    def forward(
        self,
        visual: torch.Tensor,
        language: torch.Tensor,
        attention_mask_v: Optional[torch.Tensor] = None,
        attention_mask_l: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        batch, q_len, _ = visual.shape
        l_len = language.shape[1]
        query = self._shape(self.v_proj(visual) * self.scale, batch).flatten(0, 1)
        key = self._shape(self.l_proj(language), batch).flatten(0, 1)
        value_v = self._shape(self.values_v_proj(visual), batch).flatten(0, 1)
        value_l = self._shape(self.values_l_proj(language), batch).flatten(0, 1)
        weights = torch.bmm(query, key.transpose(1, 2))
        weights = weights - weights.max()
        weights = weights.clamp(min=-50000, max=50000)

        weights_l = weights.transpose(1, 2)
        weights_l = weights_l - weights_l.max(dim=-1, keepdim=True).values
        weights_l = weights_l.clamp(min=-50000, max=50000)
        if attention_mask_v is not None:
            mask_v = attention_mask_v[:, None, None, :].repeat(1, self.num_heads, 1, 1).flatten(0, 1)
            weights_l = weights_l.masked_fill(mask_v, float("-inf"))
        if attention_mask_l is not None:
            mask_l = attention_mask_l[:, None, None, :].repeat(1, self.num_heads, 1, 1).flatten(0, 1)
            weights = weights.masked_fill(mask_l, float("-inf"))

        probs_v = F.dropout(weights.softmax(-1), self.dropout, self.training)
        probs_l = F.dropout(weights_l.softmax(-1), self.dropout, self.training)
        out_v = torch.bmm(probs_v, value_l)
        out_l = torch.bmm(probs_l, value_v)
        out_v = out_v.view(batch, self.num_heads, q_len, self.head_dim).transpose(1, 2).reshape(batch, q_len, self.embed_dim)
        out_l = out_l.view(batch, self.num_heads, l_len, self.head_dim).transpose(1, 2).reshape(batch, l_len, self.embed_dim)
        return self.out_v_proj(out_v), self.out_l_proj(out_l)


class BiAttentionBlock(nn.Module):
    def __init__(self, d_model: int, embed_dim: int, num_heads: int, dropout: float):
        super().__init__()
        self.layer_norm_v = nn.LayerNorm(d_model)
        self.layer_norm_l = nn.LayerNorm(d_model)
        self.attn = BiMultiHeadAttention(d_model, embed_dim, num_heads, dropout)
        # Official CLASP/GroundingDINO layer-scale initialization.
        self.gamma_v = nn.Parameter(torch.full((d_model,), 1e-4))
        self.gamma_l = nn.Parameter(torch.full((d_model,), 1e-4))

    def forward(self, visual, language, attention_mask_l=None):
        visual_n = self.layer_norm_v(visual)
        language_n = self.layer_norm_l(language)
        delta_v, delta_l = self.attn(
            visual_n, language_n, attention_mask_v=None,
            attention_mask_l=attention_mask_l,
        )
        return visual_n + self.gamma_v * delta_v, language_n + self.gamma_l * delta_l


class DetrEncoderLayer(nn.Module):
    """Stock-PyTorch equivalent of the MMDetection DETR encoder layer."""

    def __init__(self, d_model: int, num_heads: int = 8, dropout: float = 0.1):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(
            d_model, num_heads, dropout=dropout, batch_first=True
        )
        self.dropout1 = nn.Dropout(dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, 1024), nn.ReLU(inplace=True), nn.Dropout(dropout),
            nn.Linear(1024, d_model), nn.Dropout(dropout),
        )
        self.norm2 = nn.LayerNorm(d_model)

    def forward(self, query, query_pos=None, attn_mask=None, key_padding_mask=None):
        qk = query if query_pos is None else query + query_pos
        delta, _ = self.self_attn(
            qk, qk, query, attn_mask=attn_mask,
            key_padding_mask=key_padding_mask, need_weights=False,
        )
        query = self.norm1(query + self.dropout1(delta))
        return self.norm2(query + self.ffn(query))


class BiFormer(nn.Module):
    """The CLASP BiFormer: bi-attention then language/visual self-attention."""

    def __init__(
        self, d_model: int, embed_dim: int = 1024, num_heads: int = 8,
        num_biformers: int = 1, dropout: float = 0.1,
    ):
        super().__init__()
        self.bi_attentions = nn.ModuleList([
            BiAttentionBlock(d_model, embed_dim, num_heads, dropout)
            for _ in range(num_biformers)
        ])
        self.visual_self_attentions = nn.ModuleList([
            DetrEncoderLayer(d_model, num_heads, dropout)
            for _ in range(num_biformers)
        ])
        self.word_self_attentions = nn.ModuleList([
            DetrEncoderLayer(d_model, num_heads, dropout)
            for _ in range(num_biformers)
        ])

    def forward(
        self, visual: torch.Tensor, language: Dict[str, torch.Tensor],
        visual_pos: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        batch = visual.shape[0]
        for bi_attn, vis_attn, word_attn in zip(
            self.bi_attentions, self.visual_self_attentions, self.word_self_attentions
        ):
            embedded = language["embedded"]
            num_texts = embedded.shape[0] // batch
            packed = embedded.reshape(batch, num_texts, embedded.shape[1], embedded.shape[2]).flatten(1, 2)
            token_mask = language["text_token_mask"].reshape(batch, num_texts, -1)
            visual, packed = bi_attn(
                visual, packed, attention_mask_l=~token_mask.flatten(1, 2)
            )
            embedded = packed.reshape(batch * num_texts, -1, packed.shape[-1])
            position_ids = language["position_ids"].reshape(batch * num_texts, -1)
            # Official sub-sentence mask: repeat once per attention head.
            sentence_mask = ~language["masks"].bool()
            sentence_mask = sentence_mask.repeat(
                word_attn.self_attn.num_heads, 1, 1
            )
            embedded = word_attn(
                embedded,
                query_pos=text_sine_position(position_ids, embedded.shape[-1]),
                attn_mask=sentence_mask,
            )
            language = dict(language)
            language["embedded"] = embedded
            visual = vis_attn(visual, query_pos=visual_pos)
        return visual, language
