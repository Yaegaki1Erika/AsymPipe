"""Velocity-based edit-region detection.

Classifies each spatial latent token into ``{edit, nonedit}`` using the
signal

    signal(x, y) = cos( -v_theta(x_t),  x_cond - x_t )

evaluated once at step ``detect_step_b``.  Tokens with ``signal < cos_thresh``
are labelled ``edit``; the rest are ``nonedit``.

Hyper-parameters:

    detect_step_b : int    -- the single step at which the signal is taken.
    cos_thresh    : float  -- ``signal < cos_thresh`` => edit token.

The detector runs on rank 0, where the velocity prediction and pre-step
latents are available.  After detection the 1-D edit mask is broadcast to
every rank.
"""
from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn.functional as F


class VRADetect:
    """Single-frame velocity_cos edit detector.

    State after ``done`` becomes True:

        edit_mask_flat : [H_tok * W_tok] bool tensor on CPU
        lat_hw         : (H_tok, W_tok)

    Non-rank-0 ranks do NOT compute anything locally. They only need the
    broadcast ``edit_mask_flat``; still they should create an instance with
    matching ``detect_step_b`` / ``cos_thresh`` so send/recv gates stay
    symmetric across ranks (see notes in README).
    """

    def __init__(
        self,
        detect_step_b: int,
        cos_thresh: float,
        num_steps: int,
    ) -> None:
        assert detect_step_b is not None and int(detect_step_b) >= 0
        assert cos_thresh is not None

        self.detect_step_b: int = int(detect_step_b)
        self.cos_thresh: float = float(cos_thresh)
        self.num_steps: int = int(num_steps)

        self._cond_latent_gpu: Optional[torch.Tensor] = None

        self._edit_mask_flat: Optional[torch.Tensor] = None
        self._lat_hw: Optional[Tuple[int, int]] = None
        self._done: bool = False

    @property
    def done(self) -> bool:
        return self._done

    @property
    def edit_mask_flat(self) -> Optional[torch.Tensor]:
        return self._edit_mask_flat

    @property
    def lat_hw(self) -> Optional[Tuple[int, int]]:
        return self._lat_hw

    def set_cond_latent(self, cond_vae_images: Optional[torch.Tensor]) -> None:
        """Store cond-image VAE latent on GPU in its native [1, C, H, W] shape."""
        if cond_vae_images is None:
            return
        if not isinstance(cond_vae_images, torch.Tensor):
            return
        img = cond_vae_images
        self._cond_latent_gpu = img[0:1].detach().float().contiguous()
        B, C, H, W = self._cond_latent_gpu.shape

    def record(
        self,
        latents: torch.Tensor,
        step_idx: int,
        pred: Optional[torch.Tensor] = None,
        latents_pre: Optional[torch.Tensor] = None,
    ) -> None:
        """Called on rank 0 every step. Triggers detection exactly once at
        ``step_idx == detect_step_b``.

        Args:
            latents      : [B, C, H, W] current (post-step) latents — used only
                           to learn the spatial shape if needed.
            step_idx     : 0-indexed denoising step.
            pred         : CFG-combined velocity field at step_b, [B, C, H, W]
                           (float32 or bfloat16).
            latents_pre  : x_t BEFORE scheduler.step, [B, C, H, W].
        """
        if self._done:
            return
        if step_idx != self.detect_step_b:
            return
        if pred is None or latents_pre is None:
            self._finalize_empty(latents.shape[-2], latents.shape[-1])
            return
        if self._cond_latent_gpu is None:
            self._finalize_empty(latents.shape[-2], latents.shape[-1])
            return

        cond_gpu = self._cond_latent_gpu
        if cond_gpu.shape[-2:] != latents_pre.shape[-2:]:
            cond_gpu = F.interpolate(
                cond_gpu, size=latents_pre.shape[-2:],
                mode="bilinear", align_corners=False,
            )

        v_neg = -pred[0:1].detach().float()
        dx = (cond_gpu - latents_pre[0:1].detach().float())
        sig = F.cosine_similarity(v_neg, dx, dim=1)[0]
        signal = sig.flatten()

        H, W = latents.shape[-2], latents.shape[-1]
        N_gen = signal.numel()

        edit_mask = (signal < self.cos_thresh).cpu()

        n_edit = int(edit_mask.sum().item())
        pct = 100.0 * n_edit / max(N_gen, 1)

        self._edit_mask_flat = edit_mask
        self._lat_hw = (H, W)
        self._done = True

    def attach_from_broadcast(self, edit_mask_flat: torch.Tensor,
                              lat_hw: Tuple[int, int]) -> None:
        """Called on non-rank-0 after rank 0 detection + broadcast."""
        self._edit_mask_flat = edit_mask_flat.to(dtype=torch.bool, device="cpu").contiguous()
        self._lat_hw = (int(lat_hw[0]), int(lat_hw[1]))
        self._done = True

    def _finalize_empty(self, H: int, W: int) -> None:
        self._edit_mask_flat = torch.zeros(H * W, dtype=torch.bool)
        self._lat_hw = (int(H), int(W))
        self._done = True
