"""Official improved-diffusion U-Net, with the published timestep embeddings cached for CUDA capture."""

import functools
import sys
from pathlib import Path
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent / "ddpm_impl"))
from improved_diffusion import unet
from improved_diffusion.nn import timestep_embedding as official_embedding


@functools.lru_cache(maxsize=4)
def embedding_table(device, dim, max_period):
    return official_embedding(torch.arange(400, device=device), dim, max_period)


def integer_embedding(timesteps, dim, max_period=10000):
    return embedding_table(timesteps.device, dim, max_period)[timesteps]


unet.timestep_embedding = integer_embedding


def build_standard(n_steps=400):
    assert n_steps == 400
    return unet.UNetModel(
        in_channels=1,
        model_channels=32,
        out_channels=1,
        num_res_blocks=2,
        attention_resolutions=(4,),
        dropout=0.0,
        channel_mult=(1, 2, 2),
        conv_resample=True,
        num_classes=None,
        use_checkpoint=False,
        num_heads=1,
        use_scale_shift_norm=False,
    )
