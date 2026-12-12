"""CPU regression tests for 400-query export invariants."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch
import yaml

from cf_clasp.data import SCANNET_EMPTY_GT_SCENES
from cf_clasp.losses.grounding import CLASPCriterion
from cf_clasp.models.cf_runner import CFRunner
from cf_clasp.models.lang_encoder import generate_subsentence_masks
from cf_clasp.train import _cpu_snapshot, _scheduler_snapshot


class QueryInvariants(unittest.TestCase):
    def test_config_locks_400_cf_queries(self):
        path = Path(__file__).parents[1] / "configs" / "scannet_400q.yaml"
        cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
        self.assertEqual(cfg["cf"]["num_queries"], 400)
        self.assertEqual(cfg["data"]["lang_query"], 20)
        self.assertEqual(cfg["data"]["positive_ratio"], 0.9)
        self.assertEqual(cfg["data"]["num_concat_texts"], 2)
        self.assertEqual(cfg["data"]["semantic_label_space"], "scannet200_198_thing_classes")
        self.assertEqual(cfg["bert"]["max_length"], 256)
        self.assertEqual(tuple(cfg["matcher"].values()), (2.0, 5.0, 2.0))

    def test_export_returns_every_raw_query_without_dedup(self):
        runner = CFRunner.__new__(CFRunner)
        torch.nn.Module.__init__(runner)
        runner.num_queries = 400
        runner.d_model = 256
        queries = torch.randn(400, 256)
        # Slots 0 and 1 intentionally have the same binary mask.
        logits = torch.randn(400, 3)
        logits[1] = logits[0]
        raw = {"queries": queries, "mask_logits_sp": logits}
        output = runner.export_all_queries(raw, torch.tensor([0, 1, 2, 0, 1, 2]))
        self.assertTrue(torch.equal(output["raw_query_ids"], torch.arange(400)))
        self.assertEqual(output["masks_nq"].shape, (6, 400))
        self.assertTrue(torch.equal(output["masks_nq"][:, 0], output["masks_nq"][:, 1]))
        self.assertFalse(torch.equal(output["queries"][0], output["queries"][1]))

    def test_language_hungarian_cost_changes_assignment(self):
        criterion = CLASPCriterion(2, 5, 2)
        masks = torch.tensor([[8.0, -8.0], [8.0, -8.0]])
        gt = torch.tensor([[1.0, 0.0]])
        labels = torch.tensor([[1.0, 0.0]])
        valid = torch.tensor([True, True])
        logits_a = torch.tensor([[8.0, -8.0], [-8.0, 8.0]])
        logits_b = logits_a.flip(0)
        self.assertEqual(int(criterion.match(logits_a, masks, gt, labels, valid)[0][0]), 0)
        self.assertEqual(int(criterion.match(logits_b, masks, gt, labels, valid)[0][0]), 1)

    def test_subsentence_attention_is_block_diagonal(self):
        ids = torch.tensor([[101, 200, 1012, 201, 102]])
        mask, positions = generate_subsentence_masks(ids, [101, 102, 1012, 1029])
        self.assertFalse(bool(mask[0, 1, 3]))
        self.assertTrue(bool(mask[0, 1, 2]))
        self.assertEqual(int(positions[0, 3]), 0)

    def test_known_empty_scenes_remain_excluded(self):
        self.assertEqual(
            SCANNET_EMPTY_GT_SCENES,
            frozenset({"scene0154_00", "scene0636_00"}),
        )

    def test_checkpoint_snapshot_compacts_and_detaches_tensor_storages(self):
        base = torch.arange(24, dtype=torch.float32).reshape(4, 6)
        source = {
            "first": base[:, ::2],
            "second": base[:, 1::2],
            "nested": [base[0]],
        }
        snapshot = _cpu_snapshot(source)

        tensors = [snapshot["first"], snapshot["second"], snapshot["nested"][0]]
        self.assertTrue(all(tensor.device.type == "cpu" for tensor in tensors))
        self.assertTrue(all(tensor.is_contiguous() for tensor in tensors))
        self.assertEqual(len({tensor.storage().data_ptr() for tensor in tensors}), 3)

        expected = snapshot["first"].clone()
        base.zero_()
        self.assertTrue(torch.equal(snapshot["first"], expected))

    def test_scheduler_snapshot_drops_bound_optimizer_graph_and_resumes(self):
        parameter = torch.nn.Parameter(torch.tensor([1.0]))
        optimizer = torch.optim.AdamW([parameter], lr=1e-4)
        scheduler = torch.optim.lr_scheduler.OneCycleLR(
            optimizer, max_lr=1e-4, total_steps=10
        )
        for _ in range(3):
            optimizer.step()
            scheduler.step()

        snapshot = _scheduler_snapshot(scheduler)
        self.assertNotIn("anneal_func", snapshot)

        resumed_parameter = torch.nn.Parameter(torch.tensor([1.0]))
        resumed_optimizer = torch.optim.AdamW([resumed_parameter], lr=1e-4)
        resumed = torch.optim.lr_scheduler.OneCycleLR(
            resumed_optimizer, max_lr=1e-4, total_steps=10
        )
        resumed_optimizer.load_state_dict(optimizer.state_dict())
        resumed.load_state_dict(snapshot)
        self.assertEqual(resumed.last_epoch, scheduler.last_epoch)
        self.assertEqual(resumed.get_last_lr(), scheduler.get_last_lr())
        # PyTorch versions represent anneal_func as either a bound method or
        # a regular function. The resumed schedule must advance identically.
        if hasattr(resumed.anneal_func, "__self__"):
            self.assertIs(resumed.anneal_func.__self__, resumed)
        optimizer.step()
        scheduler.step()
        resumed_optimizer.step()
        resumed.step()
        self.assertEqual(resumed.get_last_lr(), scheduler.get_last_lr())


if __name__ == "__main__":
    unittest.main()
