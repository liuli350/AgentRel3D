"""Insert CLASP BiFormer blocks inside the native CF decoder."""
from __future__ import annotations

import weakref
from typing import Dict, List, Optional

import torch
import torch.nn as nn

from .biformer import BiFormer


class _FusedDecoderLayer(nn.Module):
    """Transparent CF layer wrapper that can see keyword positional encodings."""

    def __init__(
        self, base_layer: nn.Module, owner, layer_id: int,
        d_model: int, num_heads: int, embed_dim: int, dropout: float,
    ):
        super().__init__()
        self.base_layer = base_layer
        self.inter_biformer = BiFormer(
            d_model, embed_dim, num_heads, 1, dropout
        )
        self.group_biformer = (
            BiFormer(d_model, embed_dim, num_heads, 3, dropout)
            if layer_id % 2 == 1 else None
        )
        self.layer_id = int(layer_id)
        # weakref prevents registering the owner module recursively.
        object.__setattr__(self, "_owner_ref", weakref.ref(owner))

    def forward(self, *args, **kwargs):
        query, attention = self.base_layer(*args, **kwargs)
        owner = self._owner_ref()
        if owner is None or owner._language is None:
            return query, attention
        visual = query.permute(1, 0, 2).contiguous()
        query_pos = kwargs.get("query_pos")
        visual_pos = None if query_pos is None else query_pos.permute(1, 0, 2).contiguous()
        visual, owner._language = self.inter_biformer(
            visual, owner._language, visual_pos
        )
        if self.group_biformer is not None:
            visual, owner._language = self.group_biformer(
                visual, owner._language, visual_pos
            )
        owner._stage_languages.append(dict(owner._language))
        return visual.permute(1, 0, 2).contiguous(), attention


class DecoderLanguageFusion(nn.Module):
    """Language context controller and mechanical six-layer CLASP mapping.

    Mask3D CLASP has three groups of four multi-scale decoder steps.  Native CF
    has six decoder layers.  Two CF layers form one group: an official
    1-layer inter-BiFormer follows every layer, and the official 3-layer
    group-BiFormer follows layers 1, 3 and 5.
    """

    def __init__(
        self, decoder: nn.Module, d_model=256, num_heads=8,
        embed_dim=1024, dropout=0.1,
    ):
        super().__init__()
        layers = decoder.decoder.layers
        if len(layers) != 6:
            raise ValueError(f"CF-CLASP mapping expects six decoder layers, got {len(layers)}")
        for layer_id in range(len(layers)):
            layers[layer_id] = _FusedDecoderLayer(
                layers[layer_id], self, layer_id, d_model, num_heads,
                embed_dim, dropout,
            )
        self._language: Optional[Dict[str, torch.Tensor]] = None
        self._stage_languages: List[Dict[str, torch.Tensor]] = []

    def begin(self, language: Dict[str, torch.Tensor]) -> None:
        if self._language is not None:
            raise RuntimeError("Nested decoder language context")
        self._language = language
        self._stage_languages = []

    def finish(self) -> List[Dict[str, torch.Tensor]]:
        if self._language is None:
            raise RuntimeError("No active decoder language context")
        stages = self._stage_languages
        self._language = None
        self._stage_languages = []
        if len(stages) != 6:
            raise RuntimeError(f"Expected six language-fused CF stages, got {len(stages)}")
        return stages

    def abort(self) -> None:
        self._language = None
        self._stage_languages = []
