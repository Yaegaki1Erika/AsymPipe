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
from hunyuan_image_3.asympipe_attn import forward_local_layers_asympipe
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
            self.assertEqual(args.spa_kernel, "auto")
            with patch.object(sys, "argv", ["run", *extra, "--spa-kernel", "native"]):
                self.assertEqual(module.parse_args().spa_kernel, "native")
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

    def test_hunyuan_row_order(self):
        heights = [3, 3, 2]
        mask = (
            torch.arange(5)[None, :] < torch.tensor([0, 3, 4, 2, 1, 5, 2, 3])[:, None]
        )
        rows, inverse, patches = hy.build_row_reorder(mask, 3, heights)
        self.assertEqual(list(map(len, patches)), heights)
        self.assertEqual(rows[inverse].tolist(), list(range(sum(heights))))
        self.assertEqual(rows.tolist(), sum(patches, []))
        for width in (1, 2, 5):
            x = torch.arange(mask.shape[0] * width)
            flat = hy.expand_row_order(rows, width)
            restore = hy.expand_row_order(inverse, width)
            self.assertTrue(torch.equal(x[flat], x.view(-1, width)[rows].flatten()))
            self.assertTrue(torch.equal(x[flat][restore], x))

    def test_hunyuan_compact_across_layers(self):
        class Layer:
            self_attn = NS()

            def __call__(self, x, **kwargs):
                return (x + 1,)

        model = NS(model=NS(layers=[Layer(), Layer(), Layer()]))
        idx = torch.tensor([0, 2])
        x = torch.arange(8).view(1, 4, 2).float()
        for compact in (False, True):
            cache = {i: [torch.full_like(x, -1)] for i in range(3)}
            result = forward_local_layers_asympipe(
                model,
                x[:, idx] if compact else x,
                None,
                None,
                None,
                None,
                None,
                0,
                3,
                0,
                idx,
                cache,
                hidden_states_is_compute_subset=compact,
            )
            for i in range(3):
                expected = torch.full_like(x, -1)
                expected[:, idx] = x[:, idx] + i + 1
                self.assertTrue(torch.equal(cache[i][0], expected))
            self.assertTrue(torch.equal(result, expected))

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

    def test_joint_kv_storage_and_reordering(self):
        c = self.branch(gen=4)
        text = torch.ones(1, 2, 1, 8)
        image = torch.arange(6.0).view(1, 6, 1, 1).expand(1, 6, 1, 8)
        k, v = c.save(0, txt_k=text, txt_v=-text, img_k=image, img_v=-image)
        c.permute_generated(torch.tensor([2, 0, 1, 3]))
        c.refresh_text(0, 5 * text, -5 * text)
        with patch.dict(os.environ, QWEN_DISABLE_VIEWCAT="0"):
            self.a._pf_patch_img_slice = slice(2, 4)
            self.a._pf_patch_img_slice_q = torch.tensor([3])
            self.compute(1, 9)
        self.assertIsNone(c._joint_k_scratch)
        self.assertEqual(k.data_ptr(), c.get(0)["joint_k"].data_ptr())
        self.assertEqual(v.data_ptr(), c.get(0)["joint_v"].data_ptr())
        self.assertEqual(k[0, :, 0, 0].tolist(), [5, 5, 2, 0, 1, 9, 4, 5])
        self.assertEqual(v[0, :, 0, 0].tolist(), [-5, -5, -2, 0, -1, 9, -4, -5])
        self.assertEqual(image[0, :, 0, 0].tolist(), list(range(6)))
        c.refresh_text(0, text[:, :1], -text[:, :1])
        self.assertTrue(torch.equal(c.get(0)["joint_k"][:, 1:], k[:, 2:]))

    def test_spa_generation_cache_lifetime(self):
        for interval in (1, 3):
            c = self.branch()
            self.a._pf_spa_ctx.cfg.gen_interval = interval
            self.compute()
            entry = c.spa_by_layer[0][(0, 2)]["entries"]["img_gen"]
            self.assertEqual(entry["data"] is None, interval == 1)

    @torch.no_grad()
    def test_patch_modulation_and_compact_layers(self):
        from diffusers.models.transformers.transformer_qwenimage import (
            QwenImageTransformerBlock,
        )

        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(19)
            blocks = [QwenImageTransformerBlock(8, 1, 8).eval() for _ in range(2)]
        tr = NS(transformer_blocks=blocks)
        text = torch.zeros(1, 2, 8)
        image = torch.arange(32).view(1, 4, 8).float() / 8
        rope = (torch.ones(4, 4, dtype=torch.complex64), None)

        def run(reuse):
            c = qw.QwenKVCache(2, update_mode="asympipe")
            qw.install_asympipe_processor(tr, c)
            for i in range(2):
                c.save(
                    i,
                    txt_k=text.unsqueeze(2),
                    txt_v=text.unsqueeze(2),
                    img_k=image.unsqueeze(2),
                    img_v=image.unsqueeze(2),
                )
            outputs = []
            for step in range(3):
                mods = {} if reuse else None
                for i, sl in enumerate((slice(0, 2), slice(2, 4))):
                    qw.set_patched_mode(tr, True, sl)
                    out, _ = qw.run_local_blocks_cold_skip(
                        tr,
                        0,
                        2,
                        image[:, sl],
                        text,
                        None,
                        torch.full((1, 8), float(step)),
                        rope,
                        cache=c,
                        patch_idx=i,
                        patch_slice=sl,
                        edit_idx_in_patch=torch.tensor([1]),
                        is_refresh_step=step == 0,
                        img_mod_cache=mods,
                    )
                    outputs.append(out.clone())
            self.assertEqual(set(c.block_output), {(1, 0), (1, 1)})
            return torch.stack(outputs)

        with patch.dict(os.environ, QWEN_DISABLE_VIEWCAT="1"):
            reference = run(False)
        with (
            patch.dict(os.environ, QWEN_DISABLE_VIEWCAT="0"),
            patch.object(
                blocks[0].img_mod, "forward", wraps=blocks[0].img_mod.forward
            ) as mod,
        ):
            actual = run(True)
            self.assertEqual(mod.call_count, 3)
        torch.testing.assert_close(actual, reference, rtol=0, atol=0)

    def test_compact_stage_io(self):
        class Block:
            attn = NS()

            def __call__(self, hidden_states, **kw):
                return None, hidden_states + 1

        tr = NS(transformer_blocks=[Block(), Block()])
        c = qw.QwenKVCache(2)
        image = torch.arange(24).reshape(2, 4, 3).float()
        idx = torch.tensor([0, 3])

        def run(x, refresh=False, packed_in=False, packed_out=False):
            return qw.run_local_blocks_cold_skip(
                tr,
                0,
                2,
                x,
                None,
                None,
                None,
                (torch.zeros(4, 2), None),
                cache=c,
                patch_idx=1,
                patch_slice=slice(0, 4),
                edit_idx_in_patch=idx,
                is_refresh_step=refresh,
                compact_input=packed_in,
                compact_output=packed_out,
            )[0]

        with self.assertRaises(RuntimeError):
            run(image[:, idx], packed_in=True)
        self.assertTrue(torch.equal(run(image, refresh=True), image + 2))
        with self.assertRaises(RuntimeError):
            run(image, packed_in=True)
        for packed_in in (False, True):
            for packed_out in (False, True):
                new = image * 3
                result = run(
                    new[:, idx] if packed_in else new, False, packed_in, packed_out
                )
                expected = image + 2
                expected[:, idx] = new[:, idx] + 2
                self.assertTrue(
                    torch.equal(result, expected[:, idx] if packed_out else expected)
                )
                self.assertTrue(torch.equal(c.block_output[1, 1], expected))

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


class ExpertDispatch(unittest.TestCase):
    def test_topk_order_and_empty_experts(self):
        from hunyuan_image_3.modeling_hunyuan_image_3 import HunyuanMoE

        tokens = torch.arange(24).view(6, 4).float()
        for routes in (
            [[0]] * 6,
            [[3, 0], [0, 2], [0, 3], [2, 3], [0, 2], [3, 2]],
            [[2, 0, 1, 3]] * 6,
        ):
            idx = torch.tensor(routes)
            num_experts = 1 if idx.shape[1] == 1 else 4
            experts = [lambda x, e=e: x + 100 * e for e in range(num_experts)]
            layer = NS(experts=experts, num_experts=num_experts, moe_topk=idx.shape[1])
            expected = (tokens[:, None, :] + 100 * idx[:, :, None]).flatten(0, 1)
            with torch.no_grad():
                result = HunyuanMoE._dispatch_experts(layer, tokens, idx)
            self.assertTrue(torch.equal(result, expected))


class HunyuanMask(unittest.TestCase):
    def setUp(self):
        self.ctx = hs._SPAContext()
        self.ctx.attn = NS()
        self.ctx.cfg = hs.SPAConfig(
            cond_edit_interval=5,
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
        self.assertIn(("three", 0, 2, 1), self.ctx.attn._spa_cache)
        self.ctx.cache.set_step(9, "cache")
        self.check_mask(self.mask)
        self.assertEqual(self.ctx.cache.static_hits, 1)


if __name__ == "__main__":
    unittest.main()
