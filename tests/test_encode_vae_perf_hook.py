"""EncodeVAE's OT_PERF hook must be free at the call site, not just inside the
probe's own methods.

``perf.cache_image`` already returns immediately when the probe is disabled --
but the fork's original wiring computed its arguments (``image.shape``,
``time.perf_counter()``, a multiply) *before* calling it, once per encoded
image. That is unconditional per-item cost paid by every training run,
disabled or not. These tests pin the fix: the call site must skip that work
entirely when the probe is off, not merely call into a function that no-ops.

A hand-built ``EncodeVAE`` (fake VAE, ``_get_previous_item`` stubbed) is
enough to exercise ``get_item`` without a pipeline, a real model, or network
access.
"""

import types

import torch

import mgds.pipelineModules.EncodeVAE as encode_vae_mod
from mgds.pipelineModules.EncodeVAE import EncodeVAE


class _FakeVAE:
    """Duck-types the ``AutoencoderDC``-style ``.latent`` output path."""

    def encode(self, image):
        return types.SimpleNamespace(latent=torch.zeros(1, 4, 8, 8))


def _module(height=16, width=24):
    module = EncodeVAE(in_name="image", out_name="latent", vae=_FakeVAE())
    module._get_previous_item = lambda variation, name, index: torch.zeros(3, height, width)
    return module


def test_disabled_probe_never_invokes_the_hook(monkeypatch):
    """OT_PERF unset: perf.cache_image must not be called at all from the
    per-item hot path -- not called-then-return-early, not called."""
    monkeypatch.setattr(encode_vae_mod.perf, "enabled", False)

    def _boom(*a, **k):
        raise AssertionError("cache_image must not be called while perf is disabled")

    monkeypatch.setattr(encode_vae_mod.perf, "cache_image", _boom)

    module = _module()
    module.get_item(0, 0, "latent")  # must not raise


def test_enabled_probe_receives_the_correct_pixel_count(monkeypatch):
    calls = []
    monkeypatch.setattr(encode_vae_mod.perf, "enabled", True)
    monkeypatch.setattr(
        encode_vae_mod.perf, "cache_image",
        lambda pixels, seconds: calls.append((pixels, seconds)),
    )

    module = _module(height=16, width=24)
    module.get_item(0, 0, "latent")

    assert len(calls) == 1
    pixels, seconds = calls[0]
    assert pixels == 16 * 24
    assert seconds >= 0.0
