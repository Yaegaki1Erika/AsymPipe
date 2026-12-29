"""CPU-only regressions for distributed inference primitives."""

import os
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import run_asympipe_hunyuan as hy
import run_asympipe_qwen as qw
from hunyuan_image_3 import spa_attn as hs
from asympipe.backends.qwen_image_edit import spa_attn as qs


class Runners(unittest.TestCase):
    def test_defaults_and_switches(self):
        for module, extra, expected in [
            (hy, [], (7, 6, 4, 0.91)),
            (qw, ["--model-id", "fake"], (9, 8, 3, 0.96)),
        ]:
            with patch.object(sys, "argv", ["run"] + extra):
                args = module.parse_args()
            detect = args.detect_step_b if module is hy else args.detect_step
            delta = (
                args.nonedit_interval if module is hy else args.asympipe_cold_interval
            )
            self.assertEqual(
                (args.asympipe_warmup, detect, delta, args.cos_thresh), expected
            )
            self.assertTrue(args.use_spa and args.row_reorder)
            with patch.object(
                sys, "argv", ["run", *extra, "--no-spa", "--no-rdr", "--no-row-reorder"]
            ):
                args = module.parse_args()
            self.assertFalse(args.use_spa or args.row_reorder)
            self.assertEqual(
                args.nonedit_interval if module is hy else args.asympipe_cold_interval,
                1,
            )

    def test_cfg_zero_norm(self):
        x = torch.full((1, 2, 4), 3.0)
        self.assertTrue(torch.equal(qw.combine_cfg(x, x + 1, 4), torch.zeros_like(x)))

    def test_layers(self):
        for n in (2, 3, 4, 6, 8, 32):
            owned = [range(*hy.layer_range(32, i, n)) for i in range(n)]
            self.assertEqual(
                [layer for part in owned for layer in part], list(range(32))
            )
            lengths = list(map(len, owned))
            self.assertLessEqual(max(lengths) - min(lengths), 1)

    def test_schedule(self):
        self.assertEqual(hy.async_policy(7, 7, None, 1), (True, False))
        self.assertEqual(hy.async_policy(7, 7, 6, 1), (True, True))
        self.assertEqual(hy.async_policy(7, 7, 6, 4), (True, False))
        self.assertEqual(hy.async_policy(8, 7, 6, 4), (False, True))
        self.assertEqual(hy.async_policy(9, 7, 6, 4, after_sync=True), (True, False))

    def test_uneven_patch_round_trip(self):
        for h, w, n in [(60, 64, 8), (64, 64, 8), (3, 8, 6)]:
            x = torch.arange(h * w)
            mask = x % 7 == 0
            slices = qw.derive_patch_rows(h * w, h, w, n)
            for mode in ("block_lpt", "lpt"):
                perm, restore, new, rows = qw.build_row_reorder_indices(
                    mask, h, w, n, "cpu", mode, 4
                )
                self.assertEqual(slices, new)
                self.assertTrue(torch.equal(x[perm][restore], x))
                for part, ids in zip(new, rows):
                    self.assertEqual(part.stop - part.start, w * len(ids))
                    self.assertGreater(len(ids), 0)

    def test_equal_area_different_shapes(self):
        cond = torch.arange(1, 13).float().reshape(1, 6, 2)
        x = cond.reshape(1, 2, 3, 2).permute(0, 3, 1, 2)
        expected = F.interpolate(x, size=(3, 2), mode="bilinear", align_corners=False)
        pred = -expected.permute(0, 2, 3, 1).reshape(1, 6, 2)
        sim = qw.compute_velocity_cos_signal(
            pred, torch.zeros_like(pred), cond, (3, 2), (2, 3)
        )
        torch.testing.assert_close(sim, torch.ones(6))


class QwenCache(unittest.TestCase):
    def setUp(self):
        eye = torch.nn.Identity()
        self.a = NS(
            to_q=eye,
            to_k=eye,
            to_v=eye,
            heads=1,
            norm_q=None,
            norm_k=None,
            to_out=[eye],
            _pf_layer_idx=0,
            _pf_patched_mode=True,
            _pf_patch_img_slice=slice(0, 2),
            _pf_patch_img_slice_q=None,
        )
        self.proc = qw.AsymPipeQwenAttnProcessor()
        self.a._pf_spa_ctx = qs.QwenSPAContext()
        self.a._pf_spa_ctx.cfg = qs.QwenSPAConfig(
            enabled=True, text_interval=5, cond_interval=2
        )

    def branch(self, text=0.0, step=11, mode="asympipe", gen=2):
        ctx = self.a._pf_spa_ctx
        ctx.step_idx = step
        ctx.gen_seq = gen
        c = qw.QwenKVCache(1, update_mode=mode)
        t = torch.zeros(1, 2, 1, 8)
        i = torch.zeros(1, gen + 2, 1, 8)
        c.save(0, txt_k=t, txt_v=t + text, img_k=i, img_v=i.clone())
        self.a._pf_cache = c
        return c

    def compute(self, n=2, x=0):
        return self.proc(self.a, torch.full((1, n, 8), float(x)), torch.zeros(1, 2, 8))[
            0
        ]

    def test_cfg_and_request_isolation(self):
        positive = self.branch(3, 35)
        expected = torch.ones(1, 2, 8)
        torch.testing.assert_close(self.compute(), expected)
        self.branch(-3, 35)
        torch.testing.assert_close(self.compute(), -expected)
        self.a._pf_cache = positive
        torch.testing.assert_close(self.compute(), expected)
        self.branch(-3, 11)
        torch.testing.assert_close(self.compute(), -expected)
        self.assertTrue(qs._need_recompute(dict(data=1, last_step=35), 11, 5))

    def test_subset_commit(self):
        for mode in ("asympipe", "deferred", "refresh_frozen"):
            for disable in ("0", "1"):
                with (
                    self.subTest(mode=mode, disable=disable),
                    patch.dict(os.environ, QWEN_DISABLE_VIEWCAT=disable),
                ):
                    c = self.branch(mode=mode, gen=4)
                    c.set_kv_refresh_step(False)
                    self.a._pf_patch_img_slice = slice(0, 2)
                    self.a._pf_patch_img_slice_q = torch.tensor([1])
                    self.compute(1, 8)
                    if c._joint_v_scratch is not None:
                        c._joint_v_scratch.fill_(-42)
                        c._joint_k_scratch.fill_(-42)
                    c.commit_pending()
                    val = 0 if mode == "refresh_frozen" else 8
                    for name in ("img_k", "img_v"):
                        self.assertEqual(
                            c.get(0)[name][0, :, 0, 0].tolist(), [0, val, 0, 0, 0, 0]
                        )
                    self.a._pf_spa_ctx.patch_key = 1
                    self.a._pf_spa_ctx.step_idx += 1
                    self.a._pf_patch_img_slice = slice(2, 4)
                    self.a._pf_patch_img_slice_q = None
                    torch.testing.assert_close(
                        self.compute(), torch.full((1, 2, 8), val / 8)
                    )

    def test_all_cold_hit(self):
        c = self.branch()
        c.block_output[(0, 0)] = torch.ones(1, 2, 8)
        y, _ = qw.run_local_blocks_cold_skip(
            NS(transformer_blocks=[None]),
            0,
            1,
            torch.zeros(1, 2, 8),
            None,
            None,
            None,
            (torch.zeros(2, 8), None),
            cache=c,
            patch_idx=0,
            patch_slice=slice(0, 2),
            edit_idx_in_patch=torch.empty(0, dtype=torch.long),
            is_refresh_step=False,
        )
        self.assertTrue(torch.equal(y, c.block_output[(0, 0)]))


class HunyuanMask(unittest.TestCase):
    def setUp(self):
        self.ctx = hs._SPAContext()
        self.ctx.attn = NS()
        self.ctx.cfg = hs.SPAConfig(
            cond_nonedit_interval=5,
            gen_nonedit_interval=1,
            min_q_tokens=1,
            min_saved_kv_tokens=1,
        )
        self.ctx.is_gen_non_first = True
        self.ctx.cache = hy.AsymPipeSPACache(7, 4, 50)
        self.ctx.cache.attach_detection(torch.tensor([1, 0, 1, 0]), (2, 2))
        self.ctx.cache.set_step(8, "cache")
        self.q = torch.zeros(1, 1, 5, 8)
        self.k = torch.zeros(1, 1, 10, 8)
        self.v = torch.zeros_like(self.k)
        self.v[:, :, 6:] = 1
        self.mask = torch.ones(1, 1, 5, 10, dtype=torch.bool)
        self.mask[:, :, 0, 6:] = False

    def check_mask(self, mask):
        ref = F.scaled_dot_product_attention(self.q, self.k, self.v, attn_mask=mask)
        with (
            patch.object(hs, "_SPA_CTX", self.ctx),
            patch.object(hs, "_ORIG_SDPA", F.scaled_dot_product_attention),
        ):
            out = hs._spa_dispatch(self.q, self.k, self.v, attn_mask=mask)
        torch.testing.assert_close(out, ref)

    def test_timestep_and_additional_restrictions(self):
        self.check_mask(self.mask)
        self.assertEqual(self.ctx.cache.calls, 1)
        self.mask[:, :, 1, 6:] = False
        self.check_mask(self.mask)
        self.check_mask(self.mask.float().log())
        self.check_mask(self.mask[:, :, :1, :])
        self.assertEqual(self.ctx.cache.fallbacks, 3)

    def test_edit_only_spa_with_dense_blocks(self):
        self.ctx.cache.query_splits[0] = (torch.tensor([1, 3]), torch.tensor([0, 2, 4]))
        self.check_mask(self.mask)
        self.assertEqual(self.ctx.cache.calls, 1)
        self.assertIn(("three", 0, 2), self.ctx.attn._spa_cache)
        self.ctx.cache.set_step(9, "cache")
        self.check_mask(self.mask)
        self.assertEqual(self.ctx.cache.static_hits, 1)


if __name__ == "__main__":
    unittest.main()
