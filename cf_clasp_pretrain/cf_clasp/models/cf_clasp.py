"""CLASP language supervision on native 400-query CompetitorFormer."""
from __future__ import annotations

from typing import Any, Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .cf_runner import CFRunner
from .lang_encoder import LangEncoder
from ..losses.grounding import CLASPCriterion


class CFClasp(nn.Module):
    # Checkpoint tag (must match released epoch0199.pth).
    architecture_version = "cf_clasp_faithful_400q_20260826_r3_scannet200"

    def __init__(self, cfg: Dict[str, Any]):
        super().__init__()
        self.cfg = cfg
        self.cf = CFRunner(cfg["cf"])
        self.lang = LangEncoder(
            cfg["bert"]["path"], d_model=256,
            max_length=int(cfg["bert"]["max_length"]),
        )
        # Names and equations follow Mask3DLang.mask_module.
        self.decoder_norm_extra = nn.LayerNorm(256)
        self.extra_query_instance_embed_head = nn.Sequential(
            nn.Linear(256, 256), nn.ReLU(), nn.Linear(256, 256)
        )
        self.query_instance_embed_head = nn.Sequential(
            nn.Linear(256, 256), nn.ReLU(), nn.Linear(256, 256)
        )
        self.temperature = float(cfg["clasp"]["temperature"])
        self.criterion = CLASPCriterion(
            cost_class=float(cfg["matcher"]["cost_class"]),
            cost_mask=float(cfg["matcher"]["cost_mask"]),
            cost_dice=float(cfg["matcher"]["cost_dice"]),
        )

    @staticmethod
    def _query_matrix(query: torch.Tensor) -> torch.Tensor:
        if query.ndim == 2:
            return query
        if query.ndim == 3 and query.shape[1] == 1:
            return query[:, 0]
        if query.ndim == 3 and query.shape[0] == 1:
            return query[0]
        raise RuntimeError(f"Unsupported one-scene query shape {tuple(query.shape)}")

    def _language_logits(
        self, query: torch.Tensor, language: Dict[str, torch.Tensor],
        positive_map: torch.Tensor,
    ) -> torch.Tensor:
        # CF's returned stage query has already passed its native decoder norm,
        # which is the direct counterpart of Mask3DLang.decoder_norm.
        query = self.query_instance_embed_head(self._query_matrix(query))
        query = F.normalize(query, dim=-1)
        text = self.extra_query_instance_embed_head(
            self.decoder_norm_extra(language["embedded"])
        ).flatten(0, 1)
        token_to_phrase = positive_map.flatten(0, 1).float()
        phrase = token_to_phrase.t().matmul(text)
        phrase = phrase / token_to_phrase.sum(0, keepdim=True).t().clamp_min(1e-8)
        phrase = F.normalize(phrase, dim=-1)
        return query.matmul(phrase.t()) / self.temperature

    @staticmethod
    def _target_phrase_labels(
        target_instance_ids: List[int], phrase_instance_ids: List[List[int]],
        device: torch.device,
    ) -> torch.Tensor:
        labels = torch.zeros(
            (len(target_instance_ids), len(phrase_instance_ids)),
            dtype=torch.float32, device=device,
        )
        instance_to_target = {
            int(instance_id): target_id
            for target_id, instance_id in enumerate(target_instance_ids)
            if int(instance_id) >= 0
        }
        for phrase_id, instance_ids in enumerate(phrase_instance_ids):
            for instance_id in instance_ids:
                target_id = instance_to_target.get(int(instance_id))
                if target_id is not None:
                    labels[target_id, phrase_id] = 1.0
        return labels

    def forward(
        self,
        batch: Dict[str, Any],
        texts: List[str],
        phrase_spans: List[Tuple[int, int]],
        phrase_text_indices: List[int],
        phrase_instance_ids: List[List[int]],
        epoch: int = 0,
        return_mask_metrics: bool = False,
        return_raw: bool = False,
    ) -> Dict[str, Any]:
        if len(texts) != int(self.cfg["data"]["num_concat_texts"]):
            raise RuntimeError(
                f"Expected {self.cfg['data']['num_concat_texts']} concatenated texts, got {len(texts)}"
            )
        language = self.lang.encode(texts, batch["feats"].device)
        positive_map = self.lang.build_positive_map(
            language["offsets"], len(texts), phrase_spans,
            phrase_text_indices, batch["feats"].device,
        )
        if positive_map.shape[-1] == 0:
            raise RuntimeError("CLASP scene has no language phrases")
        raw = self.cf.forward_raw(batch, language, epoch)
        target_labels = self._target_phrase_labels(
            raw["target_instance_ids"], phrase_instance_ids, raw["queries"].device
        )
        valid_phrases = positive_map.flatten(0, 1).sum(0) > 0
        stages = []
        for stage_output, stage_language in zip(
            raw["stage_outputs"], raw["stage_languages"]
        ):
            stages.append({
                "pred_logits": self._language_logits(
                    stage_output["queries"], stage_language, positive_map
                ),
                "pred_masks": stage_output["masks"][0],
            })
        total, loss_dict, final_match = self.criterion(
            stages, raw["insts"][0].gt_spmasks.float(), target_labels,
            valid_phrases,
        )
        class_losses = [value for key, value in loss_dict.items() if key.startswith("loss_ce")]
        mask_losses = [value for key, value in loss_dict.items() if key.startswith("loss_mask")]
        dice_losses = [value for key, value in loss_dict.items() if key.startswith("loss_dice")]
        result: Dict[str, Any] = {
            "loss_total": total,
            "loss_class": torch.stack(class_losses).sum().detach(),
            "loss_mask": torch.stack(mask_losses).sum().detach(),
            "loss_dice": torch.stack(dice_losses).sum().detach(),
            "n_match": int(final_match[0].numel()),
            "n_language_phrases": int(valid_phrases.sum()),
            "n_positive_pairs": int(target_labels.sum().detach()),
            "n_instance_targets": int(raw["num_instance_targets"]),
            "empty_gt_scene": int(raw["num_instance_targets"] == 0),
        }
        if return_mask_metrics:
            result.update(self._mask_metrics(raw, batch))
        if return_raw:
            result["raw"] = raw
            result["queries_hidden_state"] = raw["queries"]
        return result

    @torch.no_grad()
    def _mask_metrics(self, raw, batch) -> Dict[str, float]:
        pred = (raw["mask_logits_sp"] > 0).float()
        gt = raw["insts"][0].gt_spmasks.to(pred.device).float()
        if gt.numel() == 0:
            return {
                "mask_gt_count": 0.0, "mask_gt_best_iou_sum": 0.0,
                "mask_gt_recall025_count": 0.0, "mask_gt_recall050_count": 0.0,
            }
        counts = torch.bincount(
            batch["superpoints"].long(), minlength=pred.shape[1]
        ).to(pred.dtype)
        intersection = (pred * counts[None]).matmul(gt.t())
        pred_count = (pred * counts[None]).sum(1, keepdim=True)
        gt_count = (gt * counts[None]).sum(1)[None]
        iou = intersection / (pred_count + gt_count - intersection).clamp_min(1.0)
        best = iou.max(0).values
        return {
            "mask_gt_count": float(best.numel()),
            "mask_gt_best_iou_sum": float(best.sum()),
            "mask_gt_recall025_count": float((best >= 0.25).sum()),
            "mask_gt_recall050_count": float((best >= 0.50).sum()),
        }
