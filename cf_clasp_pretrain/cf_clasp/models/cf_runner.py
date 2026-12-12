"""CompetitorFormer adapter for CF-CLASP."""
from __future__ import annotations

import os
import sys
from copy import deepcopy
from typing import Any, Dict

import torch
import torch.nn as nn

from .decoder_fusion import DecoderLanguageFusion


def _ensure_cf(repo_root: str) -> None:
    root = os.path.abspath(repo_root)
    if root not in sys.path:
        sys.path.insert(0, root)


class CFRunner(nn.Module):
    """Run all 400 native CF slots with CLASP language fusion in the decoder."""

    def __init__(self, cfg: Dict[str, Any]):
        super().__init__()
        _ensure_cf(cfg["repo_root"])
        import gorilla
        from competitorformer.model import CompetitorFormer

        cf_cfg = gorilla.Config.fromfile(cfg["config"])
        model_cfg = deepcopy(dict(cf_cfg.model))
        if model_cfg.pop("name") != "CompetitorFormer":
            raise ValueError("Configured model is not CompetitorFormer")
        if int(model_cfg["decoder"]["num_query"]) != 400:
            raise ValueError("CF-CLASP keeps the checkpoint's native 400 queries")
        if int(model_cfg["decoder"]["d_model"]) != 256:
            raise ValueError("Expected native CompetitorFormer d_model=256")
        self.model = CompetitorFormer(**model_cfg)
        checkpoint = torch.load(cfg["checkpoint"], map_location="cpu")
        state = checkpoint.get("model", checkpoint)
        missing, unexpected = self.model.load_state_dict(state, strict=False)
        if missing or unexpected:
            raise RuntimeError(
                f"Base CompetitorFormer checkpoint mismatch: missing={missing}, unexpected={unexpected}"
            )
        self.num_queries = 400
        self.d_model = 256
        self.fusion = DecoderLanguageFusion(
            self.model.decoder,
            d_model=256,
            num_heads=int(cfg.get("num_heads", 8)),
            embed_dim=int(cfg.get("biformer_embed_dim", 1024)),
            dropout=float(cfg.get("biformer_dropout", 0.1)),
        )
        for parameter in self.model.parameters():
            parameter.requires_grad_(True)

    @staticmethod
    def _query_matrix(query: torch.Tensor, batch_size: int) -> torch.Tensor:
        if query.ndim == 2:
            return query
        if query.ndim != 3 or batch_size != 1:
            raise RuntimeError(f"Expected one scene of queries, got {tuple(query.shape)}")
        if query.shape[1] == batch_size:
            return query[:, 0]
        if query.shape[0] == batch_size:
            return query[0]
        raise RuntimeError(f"Unknown query layout {tuple(query.shape)}")

    @staticmethod
    def _validate_targets(inst: Any, num_superpoints: int) -> int:
        count = int(inst.gt_labels.numel())
        if count == 0:
            return 0
        if inst.gt_spmasks.shape != (count, num_superpoints):
            raise RuntimeError(
                f"GT superpoint masks {tuple(inst.gt_spmasks.shape)} != {(count, num_superpoints)}"
            )
        return count

    def forward_raw(
        self,
        batch: Dict[str, Any],
        language: Dict[str, torch.Tensor],
        epoch: int = 0,
    ) -> Dict[str, Any]:
        import pointgroup_ops
        import spconv.pytorch as spconv
        from torch_scatter import scatter_mean

        voxel_feats = pointgroup_ops.voxelization(batch["feats"], batch["v2p_map"])
        batch_size = len(batch["batch_offsets"]) - 1
        if batch_size != 1:
            raise RuntimeError("CF-CLASP currently forwards one scene at a time")
        sparse = spconv.SparseConvTensor(
            voxel_feats, batch["voxel_coords"].int(), batch["spatial_shape"], batch_size
        )
        sp_coords = scatter_mean(batch["coords_float"], batch["superpoints"], dim=0)
        sp_feats, _, _ = self.model.extract_feat(
            sparse, batch["superpoints"], batch["p2v_map"], sp_coords,
            batch["coords_float"],
        )
        self.model.epoch = int(epoch)
        self.fusion.begin(language)
        try:
            raw_out, _, self_attention = self.model.decoder(
                sp_feats, sp_coords, batch["batch_offsets"], int(epoch)
            )
            stage_languages = self.fusion.finish()
        except Exception:
            self.fusion.abort()
            raise

        queries = self._query_matrix(raw_out["queries"], batch_size)
        if queries.shape != (self.num_queries, self.d_model):
            raise RuntimeError(f"Unexpected final query shape {tuple(queries.shape)}")
        masks = raw_out["masks"][0]
        insts = [item.to(queries.device) for item in batch["insts"]]
        target_count = self._validate_targets(insts[0], masks.shape[1])
        stage_outputs = list(raw_out.get("aux_outputs", [])) + [raw_out]
        if len(stage_outputs) != 6 or len(stage_languages) != 6:
            raise RuntimeError("CF decoder must expose six supervised stages")
        return {
            "raw_out": raw_out,
            "stage_outputs": stage_outputs,
            "stage_languages": stage_languages,
            "queries": queries,
            "mask_logits_sp": masks,
            "insts": insts,
            "target_instance_ids": list(batch["target_instance_ids"]),
            "num_instance_targets": target_count,
            "scan_id": batch["scan_ids"][0],
            "self_attention": self_attention,
        }

    @torch.no_grad()
    def export_all_queries(self, raw: Dict[str, Any], superpoints: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Return slots 0..399 exactly once; no ranking, NMS or deduplication."""
        ids = torch.arange(self.num_queries, device=raw["queries"].device)
        masks_sp = raw["mask_logits_sp"] > 0
        masks_nq = masks_sp[:, superpoints.long()].transpose(0, 1).contiguous()
        return {
            "raw_query_ids": ids,
            "queries": raw["queries"],
            "masks_nq": masks_nq.bool(),
            "mask_logits_sp": raw["mask_logits_sp"],
        }
