"""Regression tests for default Hunyuan inference kernels."""

import importlib.util
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import run_asympipe_hunyuan as hy
from hunyuan_image_3 import modeling_hunyuan_image_3 as model
from hunyuan_image_3 import spa_attn as spa


class CompactKV(unittest.TestCase):
    def test_flags(self):
        with patch.object(sys, "argv", ["run"]):
            args = hy.parse_args()
        self.assertTrue(args.spa_compact_kv and args.use_spa and args.row_reorder)
        self.assertEqual(args.moe_impl, "triton")
        self.assertEqual(args.spa_kernel, "auto")
        self.assertEqual(model.HunyuanImage3Config().moe_impl, args.moe_impl)
        cfg = spa.SPAConfig()
        self.assertTrue(cfg.compact_kv and cfg.can_use_three_source())
        for name in ("cond_edit", "cond_nonedit", "gen_edit", "gen_nonedit"):
            self.assertEqual(cfg.interval_of(name), getattr(args, f"spa_{name}_interval"))
        for flags, impl, compact in [
            (["--moe-impl", "eager"], "eager", True),
            (["--no-spa-compact-kv"], "triton", False),
            (["--moe-impl", "eager", "--no-spa-compact-kv"], "eager", False),
            (["--moe-impl", "flashinfer", "--spa-compact-kv"], "flashinfer", True),
        ]:
            with patch.object(sys, "argv", ["run", *flags]):
                args = hy.parse_args()
            self.assertEqual((args.moe_impl, args.spa_compact_kv), (impl, compact))

    @staticmethod
    def context(compact):
        c = spa._SPAContext()
        c.attn = NS()
        c.is_gen_non_first = True
        c.cfg = spa.SPAConfig(
            compact_kv=compact,
            cond_edit_interval=5,
            cond_nonedit_interval=5,
            gen_nonedit_interval=1,
            min_q_tokens=1,
            min_saved_kv_tokens=1,
        )
        c.cache = hy.AsymPipeSPACache(7, 4, 50)
        c.cache.attach_detection(torch.ones(6), (2, 3))
        c.cache.set_step(8, "cache")
        return c

    def test_grouped_heads_and_masked_special_row(self):
        torch.manual_seed(56)
        ctx, ref = self.context(True), self.context(False)
        mask = torch.ones(2, 1, 4, 17, dtype=torch.bool)
        mask[0, :, 0, 6:] = False
        mask[1, :, 0, 11:] = False
        with (
            patch.object(spa, "_SPA_CTX", ctx),
            patch.object(spa, "_ORIG_SDPA", F.scaled_dot_product_attention),
        ):
            for step in [8, 9, 13]:
                ctx.cache.set_step(step, "cache")
                ref.cache.set_step(step, "cache")
                q = torch.randn(2, 8, 4, 16)
                k, v = torch.randn(2, 2, 2, 17, 16)
                out = spa.try_compact_kv(ctx.attn, q, k, v, mask)
                expanded = spa._spa_queries(
                    q, model.repeat_kv(k, 4), model.repeat_kv(v, 4), mask, None, ref
                )
                torch.testing.assert_close(out, expanded, atol=2e-6, rtol=2e-5)
        self.assertEqual(ctx.cache.static_hits, 1)

    def test_fallbacks(self):
        c = self.context(True)
        q = torch.randn(2, 8, 4, 16)
        k, v = torch.randn(2, 2, 2, 17, 16)
        m = torch.ones(2, 1, 4, 17, dtype=torch.bool)
        m[..., 1, 5] = False
        with (
            patch.object(spa, "_SPA_CTX", c),
            patch.object(spa, "_ORIG_SDPA", F.scaled_dot_product_attention),
        ):
            for mask in (m, m.float(), m.expand(2, 8, 4, 17), m[:, :, :1]):
                self.assertIsNone(spa.try_compact_kv(c.attn, q, k, v, mask))
            c.cache.set_step(12, "full")
            self.assertIsNone(spa.try_compact_kv(c.attn, q, k, v, None))
            c.cache.set_step(13, "cache")
            c.cache.query_splits[0] = (torch.tensor([1, 3]), torch.tensor([0, 2]))
            self.assertIsNone(spa.try_compact_kv(c.attn, q, k, v, None))
        self.assertEqual(c.cache.calls, 0)


@unittest.skipUnless(
    torch.version.cuda
    and torch.cuda.is_available()
    and torch.cuda.get_device_capability()[0] >= 8
    and importlib.util.find_spec("triton"),
    "requires Triton and SM80+ CUDA",
)
class ExpertKernels(unittest.TestCase):
    def make(self, top=4, **kw):
        torch.manual_seed(72)
        config = model.HunyuanImage3Config(
            hidden_size=256,
            moe_intermediate_size=128,
            num_experts=8,
            moe_topk=top,
            use_mixed_mlp_moe=True,
            **kw,
        )
        layer = model.HunyuanMoE(config, 0).cuda().bfloat16().eval()
        layer.gate.wg.float()
        return layer

    @torch.no_grad()
    def test_experts_and_storage(self):
        for top in (1, 2, 4, 8):
            with self.subTest(top=top):
                layer = self.make(top)
                state = {k: v.clone() for k, v in layer.state_dict().items()}
                self.assertTrue(layer.prepare_triton_experts())
                packed = layer._packed_experts
                self.assertTrue(layer.prepare_triton_experts())
                self.assertIs(layer._packed_experts, packed)
                for i, e in enumerate(layer.experts):
                    self.assertEqual(e.gate_and_up_proj.weight.data_ptr(), packed[0][i].data_ptr())
                    self.assertEqual(e.down_proj.weight.data_ptr(), packed[1][i].data_ptr())
                torch.testing.assert_close(layer.state_dict(), state, rtol=0, atol=0)
                for count in (3, 79, 151):
                    x = torch.randn(2, count, 256, device="cuda", dtype=torch.bfloat16)
                    if count == 79:
                        x = x[:, :1].expand(-1, count, -1)
                    layer.moe_impl = "eager"
                    ref = layer(x)
                    layer.moe_impl = "triton"
                    with patch.object(layer, "_dispatch_experts", side_effect=AssertionError):
                        out = layer(x)
                    torch.testing.assert_close(out, ref, atol=0.004, rtol=0.01)
                layer.float()
                self.assertIsNone(layer._packed_experts)

    @torch.no_grad()
    def test_lazy_default_and_fallback(self):
        from hunyuan_image_3 import _moe_triton

        layer = self.make()
        x = torch.randn(1, 5, 256, device="cuda", dtype=torch.bfloat16)
        self.assertIsNone(layer._packed_experts)
        with patch.object(layer, "_dispatch_experts", side_effect=AssertionError):
            layer(x)
        self.assertIsNotNone(layer._packed_experts)
        layer.moe_impl = "eager"
        ref = layer(x)
        layer.moe_impl = "triton"
        error = _moe_triton.OutOfResources(2, 1, "shared memory")
        with patch.object(_moe_triton, "run", side_effect=error) as run:
            with self.assertWarns(RuntimeWarning):
                torch.testing.assert_close(layer(x), ref, atol=0, rtol=0)
            torch.testing.assert_close(layer(x), ref, atol=0, rtol=0)
            run.assert_called_once()

    @torch.no_grad()
    def test_ineligible_and_deterministic(self):
        self.assertFalse(self.make(mlp_bias=True).prepare_triton_experts())
        self.assertFalse(self.make().train().prepare_triton_experts())
        layer = self.make()
        self.assertTrue(layer.prepare_triton_experts())
        x = torch.randn(1, 5, 256, device="cuda", dtype=torch.bfloat16)
        with (
            patch.object(torch, "are_deterministic_algorithms_enabled", return_value=True),
            patch.object(layer, "_dispatch_experts", wraps=layer._dispatch_experts) as dispatch,
        ):
            layer(x)
            dispatch.assert_called_once()


if __name__ == "__main__":
    unittest.main()
