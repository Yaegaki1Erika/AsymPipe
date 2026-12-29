"""Numerical and cache-lifetime checks for the SPA fast paths."""

import importlib.util
import math
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "asympipe"), str(ROOT / "asympipe/backends")]

from asympipe.backends.qwen_image_edit import spa_attn as qs
from asympipe.core import spa_kernels as kernels
from hunyuan_image_3 import spa_attn as hs


class DispatchTest(unittest.TestCase):
    def test_cpu_without_backend(self):
        x = torch.randn(1, 2, 8, 64, dtype=torch.float16)
        l = torch.zeros(x.shape[:-1])
        with patch.object(kernels, "_backend", side_effect=AssertionError):
            self.assertIsNone(kernels.try_attention(x, x, x, x, l, 0.125, "auto"))
            self.assertIsNone(kernels.try_merge(x, l, x, l, "auto"))


@unittest.skipUnless(
    torch.version.cuda
    and torch.cuda.is_available()
    and torch.cuda.get_device_capability()[0] >= 8
    and importlib.util.find_spec("triton"),
    "requires Triton and an SM80+ CUDA device",
)
class FusedSPATest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)

    def test_strided_attention_against_float32(self):
        for dtype, dim, m, n in [
            (torch.float16, 64, 1, 1),
            (torch.float16, 128, 33, 128),
            (torch.bfloat16, 64, 67, 131),
            (torch.bfloat16, 128, 128, 256),
        ]:
            with self.subTest(dtype=dtype, dim=dim, m=m, n=n):

                def tensor(length):
                    return torch.randn(2, length + 5, 3, dim, dtype=dtype, device="cuda")[
                        :, 5:
                    ].transpose(1, 2)

                q, k, v = tensor(m), tensor(n), tensor(n)
                cached = tensor(m)
                lse = torch.randn(2, m, 3, device="cuda").transpose(1, 2) + math.log(n)
                lse[:, 0] = -torch.inf
                lse[:, 1] = 1000
                scale = 0.7 / math.sqrt(dim)
                logits = (q.float() @ k.float().transpose(-1, -2)) * scale
                weights = torch.cat([lse.unsqueeze(-1), logits], dim=-1).softmax(-1)
                ref = weights[..., :1] * cached.float() + weights[..., 1:] @ v.float()
                for seq_first in (False, True):
                    out = kernels.try_attention(
                        q, k, v, cached, lse, scale, "triton", seq_first=seq_first
                    )
                    self.assertIsNotNone(out)
                    self.assertTrue((out.transpose(1, 2) if seq_first else out).is_contiguous())
                    tol = 0.008 if dtype == torch.bfloat16 else 0.001
                    torch.testing.assert_close(out.float(), ref, rtol=tol, atol=tol)

    def test_refresh_and_split_kv_against_float32(self):
        # Nonuniform final KV tiles, including a partial tile on only one split.
        for m, mode, splits in [(17, "triton", 1), (35, "auto", 3), (129, "auto", 2)]:
            with self.subTest(m=m):
                n, d = 3073, 128

                def rand(length):
                    return torch.randn(
                        1, length, 24, d, dtype=torch.bfloat16, device="cuda"
                    ).transpose(1, 2)

                q, k, v = rand(m), rand(n), rand(n)
                scale = 1 / math.sqrt(d)
                logits = (q.float() @ k.float().transpose(-1, -2)) * scale
                ref = logits.softmax(-1) @ v.float()
                backend = kernels._backend(q.device)
                with (
                    patch.object(kernels, "_hopper", return_value=True),
                    patch.object(backend, "attention", wraps=backend.attention) as call,
                ):
                    cached, lse = kernels.try_attention(q, k, v, None, None, scale, mode)
                    self.assertEqual(call.call_args.args[-1], splits)
                    torch.testing.assert_close(
                        lse, torch.logsumexp(logits, -1), rtol=1e-5, atol=1e-5
                    )
                    torch.testing.assert_close(cached.float(), ref, rtol=0.01, atol=0.001)
                    # Equal log masses must give both sources equal weight,
                    # independent of how many splits processed the fresh source.
                    out = kernels.try_attention(q, k, -v, cached, lse, scale, mode, seq_first=True)
                    self.assertEqual(call.call_args.args[-1], splits)
                    self.assertTrue(out.transpose(1, 2).is_contiguous())
                    self.assertLess(float(out.abs().max()), 0.001)

    def test_merge_log_mass_and_empty_sources(self):
        a, b = torch.randn(2, 2, 3, 35, 128, device="cuda", dtype=torch.bfloat16)
        la, lb = torch.randn(2, 2, 35, 3, device="cuda").transpose(-1, -2)
        la[:, :, :2] = -torch.inf
        lb[:, :, 0] = -torch.inf
        lb[:, :, 2] = 10000
        out, lse = kernels.try_merge(a, la, b, lb, "merge", write_lse=True)
        torch.testing.assert_close(lse, torch.logaddexp(la, lb), atol=1e-6, rtol=1e-6)
        w = (la - lb).sigmoid().unsqueeze(-1).nan_to_num()
        ref = a.float() * w + b.float() * (1 - w)
        ref[:, :, 0] = 0
        torch.testing.assert_close(out.float(), ref, atol=0.008, rtol=0.005)
        second, saved = kernels.try_merge(a, la, b, lb, "merge", seq_first=True)
        self.assertIsNone(saved)
        torch.testing.assert_close(second, out, rtol=0, atol=0)

    def test_fallback_without_triton(self):
        q = torch.randn(1, 24, 4, 128, device="cuda", dtype=torch.bfloat16)
        k = torch.randn(1, 24, 4096, 128, device=q.device, dtype=q.dtype)
        lse = torch.zeros(q.shape[:-1], device=q.device)
        with patch.object(kernels, "_backend", return_value=None):
            self.assertIsNone(kernels.try_attention(q, k, k, q, lse, 1.0, "auto"))
            self.assertIsNone(kernels.try_merge(q, lse, q, lse, "auto"))

    def test_guards(self):
        q = torch.randn(1, 2, 4, 64, device="cuda", dtype=torch.float16)
        l = torch.zeros(q.shape[:-1], device=q.device)
        for k, scale in [
            (q, 0.0),
            (q, -1.0),
            (q, float("nan")),
            (q[:, :, :0], 1.0),
            (q[:, :1], 1.0),
        ]:
            self.assertIsNone(kernels.try_attention(q, k, k, q, l, scale, "triton"))
        self.assertIsNone(kernels.try_attention(q, q, q, q, l, 1.0, "native"))
        self.assertIsNone(kernels.try_merge(q, l, q, l, "native"))
        self.assertIsNone(kernels.try_attention(q, q, q, q, l[:, :, :1], 1.0, "triton"))
        self.assertIsNone(kernels.try_attention(q, q, q, q, l, 1.0, "merge"))
        with torch.enable_grad():
            self.assertIsNone(kernels.try_attention(q.requires_grad_(), q, q, q, l, 1.0, "triton"))

    def test_qwen_refresh_and_reuse(self):
        def ctx(mode, gen):
            c = qs.QwenSPAContext()
            c.cfg = qs.QwenSPAConfig(
                enabled=True, text_interval=2, cond_interval=3, gen_interval=gen, kernel=mode
            )
            c.txt_seq, c.gen_seq, c.cond_seq = 17, 129, 79
            return c

        for gen in [1, 3]:
            ref, fast = ctx("native", gen), ctx("triton", gen)
            for step in [0, 1, 2, 3, 4, 0]:
                ref.step_idx = fast.step_idx = step
                q = torch.randn(1, 33, 4, 128, dtype=torch.bfloat16, device="cuda")
                k, v = torch.randn(2, 1, 225, 4, 128, dtype=q.dtype, device=q.device)
                expected = qs.spa_attention(q, k, v, ctx=ref)
                with patch.object(qs, "_attn_with_lse", wraps=qs._attn_with_lse) as calls:
                    actual = qs.spa_attention(q, k, v, ctx=fast)
                    if step == 1:
                        self.assertEqual(calls.call_count, 0)
                self.assertTrue(actual.is_contiguous())
                torch.testing.assert_close(actual, expected, atol=0.004, rtol=0.012)
                entry = fast.module_cache[(0, 33)]["entries"]["img_gen"]
                self.assertEqual(entry["data"] is None, gen == 1)
                self.assertEqual(
                    entry["last_step"], ref.module_cache[(0, 33)]["entries"]["img_gen"]["last_step"]
                )

    def test_hunyuan_reuses_static_only(self):
        def ctx(mode):
            c = hs._SPAContext()
            c.cfg = hs.SPAConfig(
                cond_edit_interval=5,
                cond_nonedit_interval=5,
                gen_nonedit_interval=1,
                min_q_tokens=1,
                min_saved_kv_tokens=1,
                kernel=mode,
            )
            c.attn = NS()
            c.cache = NS(_detect_lat_hw=(8, 16), static_hits=0, _n_special_tokens=1)
            return c

        ref, fast = ctx("native"), ctx("triton")
        for step in [8, 9, 13]:
            q = torch.randn(2, 4, 65, 128, dtype=torch.bfloat16, device="cuda")
            k, v = torch.randn(2, 2, 4, 274, 128, dtype=q.dtype, device=q.device)
            ref.cache.current_step = fast.cache.current_step = step
            expected = hs._spa_compute_three(q, k, v, None, None, ref)
            with patch.object(hs, "_attn_with_lse", wraps=hs._attn_with_lse) as calls:
                actual = hs._spa_compute_three(q, k, v, None, None, fast)
                self.assertEqual(calls.call_count, int(step != 9))
            torch.testing.assert_close(actual, expected, atol=0.004, rtol=0.012)
        self.assertEqual(fast.cache.static_hits, 1)


if __name__ == "__main__":
    unittest.main()
