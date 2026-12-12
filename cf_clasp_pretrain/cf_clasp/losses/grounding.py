"""Official CLASP language-aware Hungarian matching and set losses."""
from __future__ import annotations

from typing import Dict, List, Tuple

import torch
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment


def binary_focal_cost(pred: torch.Tensor, target: torch.Tensor, alpha=0.25, gamma=2.0):
    probability = pred.flatten(1).sigmoid()
    target = target.flatten(1).float()
    negative = -(1 - probability + 1e-12).log() * (1 - alpha) * probability.pow(gamma)
    positive = -(probability + 1e-12).log() * alpha * (1 - probability).pow(gamma)
    return torch.einsum("nc,mc->nm", positive, target) + torch.einsum(
        "nc,mc->nm", negative, 1 - target
    )


def batch_mask_bce(pred: torch.Tensor, target: torch.Tensor):
    width = pred.shape[1]
    positive = F.binary_cross_entropy_with_logits(pred, torch.ones_like(pred), reduction="none")
    negative = F.binary_cross_entropy_with_logits(pred, torch.zeros_like(pred), reduction="none")
    return (
        torch.einsum("nc,mc->nm", positive, target)
        + torch.einsum("nc,mc->nm", negative, 1 - target)
    ) / width


def batch_dice(pred: torch.Tensor, target: torch.Tensor):
    pred = pred.sigmoid().flatten(1)
    numerator = 2 * torch.einsum("nc,mc->nm", pred, target)
    denominator = pred.sum(-1)[:, None] + target.sum(-1)[None]
    return 1 - (numerator + 1) / (denominator + 1)


def sigmoid_focal_loss(pred: torch.Tensor, target: torch.Tensor, gamma=2.0):
    """torchvision sigmoid_focal_loss defaults (alpha=-1, gamma=2)."""
    probability = pred.sigmoid()
    ce = F.binary_cross_entropy_with_logits(pred, target, reduction="none")
    p_t = probability * target + (1 - probability) * (1 - target)
    return ce * (1 - p_t).pow(gamma)


class CLASPCriterion:
    """Same class/mask/dice matching and losses as language-mode CLASP."""

    def __init__(self, cost_class=2.0, cost_mask=5.0, cost_dice=2.0):
        self.cost_class = float(cost_class)
        self.cost_mask = float(cost_mask)
        self.cost_dice = float(cost_dice)

    @torch.no_grad()
    def match(
        self, pred_logits: torch.Tensor, pred_masks: torch.Tensor,
        gt_masks: torch.Tensor, target_phrase_labels: torch.Tensor,
        valid_phrases: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if gt_masks.shape[0] == 0:
            empty = torch.empty(0, dtype=torch.long, device=pred_logits.device)
            return empty, empty
        class_cost = binary_focal_cost(
            pred_logits[:, valid_phrases], target_phrase_labels[:, valid_phrases]
        )
        mask_cost = batch_mask_bce(pred_masks.float(), gt_masks.float())
        dice_cost = batch_dice(pred_masks.float(), gt_masks.float())
        cost = (
            self.cost_class * class_cost
            + self.cost_mask * mask_cost
            + self.cost_dice * dice_cost
        )
        query_ids, target_ids = linear_sum_assignment(cost.detach().cpu())
        return (
            torch.as_tensor(query_ids, device=pred_logits.device, dtype=torch.long),
            torch.as_tensor(target_ids, device=pred_logits.device, dtype=torch.long),
        )

    def stage_loss(
        self, pred_logits: torch.Tensor, pred_masks: torch.Tensor,
        gt_masks: torch.Tensor, target_phrase_labels: torch.Tensor,
        valid_phrases: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor], Tuple[torch.Tensor, torch.Tensor]]:
        query_ids, target_ids = self.match(
            pred_logits, pred_masks, gt_masks, target_phrase_labels, valid_phrases
        )
        class_target = torch.zeros_like(pred_logits)
        if query_ids.numel():
            class_target[query_ids] = target_phrase_labels[target_ids]
        class_loss = sigmoid_focal_loss(
            pred_logits[:, valid_phrases], class_target[:, valid_phrases]
        ).sum() / (class_target[:, valid_phrases].sum() + 1.0)

        if query_ids.numel():
            matched_pred = pred_masks[query_ids]
            matched_gt = gt_masks[target_ids].float()
            count = float(matched_gt.shape[0])
            mask_loss = F.binary_cross_entropy_with_logits(
                matched_pred, matched_gt, reduction="none"
            ).mean(1).sum() / count
            probability = matched_pred.sigmoid().flatten(1)
            target = matched_gt.flatten(1)
            numerator = 2 * (probability * target).sum(-1)
            denominator = probability.sum(-1) + target.sum(-1)
            dice_loss = (1 - (numerator + 1) / (denominator + 1)).sum() / count
        else:
            zero = pred_masks.sum() * 0.0
            mask_loss = zero
            dice_loss = zero
        total = (
            self.cost_class * class_loss
            + self.cost_mask * mask_loss
            + self.cost_dice * dice_loss
        )
        return total, {
            "loss_ce": class_loss,
            "loss_mask": mask_loss,
            "loss_dice": dice_loss,
        }, (query_ids, target_ids)

    def __call__(
        self, stages: List[Dict[str, torch.Tensor]], gt_masks: torch.Tensor,
        target_phrase_labels: torch.Tensor, valid_phrases: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor], Tuple[torch.Tensor, torch.Tensor]]:
        total = gt_masks.sum() * 0.0
        losses: Dict[str, torch.Tensor] = {}
        final_match = None
        for stage_id, stage in enumerate(stages):
            stage_total, stage_losses, match = self.stage_loss(
                stage["pred_logits"], stage["pred_masks"], gt_masks,
                target_phrase_labels, valid_phrases,
            )
            total = total + stage_total
            suffix = "" if stage_id == len(stages) - 1 else f"_{stage_id}"
            losses.update({key + suffix: value for key, value in stage_losses.items()})
            final_match = match
        return total, losses, final_match
