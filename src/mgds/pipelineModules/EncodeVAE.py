import time
from contextlib import nullcontext

import torch
from diffusers import AutoencoderKL, AutoencoderDC, AutoencoderKLQwenImage, AutoencoderKLFlux2
from diffusers.models.autoencoders.autoencoder_kl_hunyuan_video import AutoencoderKLHunyuanVideo

from mgds.perf_probe import perf
from mgds.PipelineModule import PipelineModule
from mgds.pipelineModuleTypes.RandomAccessPipelineModule import RandomAccessPipelineModule


class EncodeVAE(
    PipelineModule,
    RandomAccessPipelineModule,
):
    def __init__(
            self,
            in_name: str,
            out_name: str,
            vae: AutoencoderKL | AutoencoderDC | AutoencoderKLHunyuanVideo | AutoencoderKLQwenImage | AutoencoderKLFlux2,
            autocast_contexts: list[torch.autocast | None] = None,
            dtype: torch.dtype | None = None,
            sample_mode: str = "sample",
    ):
        super(EncodeVAE, self).__init__()
        self.in_name = in_name
        self.out_name = out_name
        self.vae = vae

        self.autocast_contexts = [nullcontext()] if autocast_contexts is None else autocast_contexts
        self.dtype = dtype

    def length(self) -> int:
        return self._get_previous_length(self.in_name)

    def get_inputs(self) -> list[str]:
        return [self.in_name]

    def get_outputs(self) -> list[str]:
        return [self.out_name]

    def get_item(self, variation: int, index: int, requested_name: str = None) -> dict:
        image = self._get_previous_item(variation, self.in_name, index)

        if self.dtype:
            image = image.to(dtype=self.dtype)

        # With high concurrency, we can occasionally get memory spikes here
        # that prevent allocation even if we're nowhere near the memory limit
        # of the GPU. So try a few times.
        # Guarded at the call site, not just inside perf.cache_image: this runs once
        # per image, so an unconditional time.perf_counter() + shape() + multiply
        # would be real (if tiny) unconditional cost on every dataloader item. The
        # `if perf.enabled` check makes the disabled path a single attribute read.
        __vae_t0 = time.perf_counter() if perf.enabled else None
        retries = 0
        while True:
            try:
                with self._all_contexts(self.autocast_contexts):
                    vae_output = self.vae.encode(image.unsqueeze(0))
                    if hasattr(vae_output, "latent_dist"):
                        output = vae_output.latent_dist
                    if hasattr(vae_output, "latent"):
                        output = vae_output.latent.squeeze(dim=0)
                    break
            except RuntimeError:
                retries += 1
                if retries > 3:
                    raise
        if perf.enabled:
            # pixels of the source image (..., H, W); coarse wall-clock proxy (encode is async)
            perf.cache_image(int(image.shape[-1]) * int(image.shape[-2]), time.perf_counter() - __vae_t0)

        return {
            self.out_name: output
        }
