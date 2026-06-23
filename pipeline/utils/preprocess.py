from .image_utils import fit_center_crop
from .fft_utils import low_frequency_component, build_masked_image

from typing import Tuple
from PIL import Image

import torch

def prepare_input_latents(
    pipe,
    device: torch.device,
    opts,
    rembg_session=None
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    obj_image = Image.open(opts.obj_image_path).convert("RGB")
    obj_image = fit_center_crop(obj_image, target_wh=(opts.size, opts.size))
    mat_image = Image.open(opts.mat_image_path).convert("RGB")
    mat_image = fit_center_crop(mat_image, target_wh=(opts.size, opts.size))

    obj_mat_low_image, mat_low_image, mat_tiled_image, obj_mask = low_frequency_component(obj_image, mat_image, opts, session=rembg_session)
    _, _, _, mat_mask = low_frequency_component(mat_image, obj_image, opts, session=rembg_session)

    obj_image = pipe.image_processor.preprocess(obj_image)
    obj_image = obj_image.to(device, dtype=torch.bfloat16)
    obj_mat_low_image = pipe.image_processor.preprocess(obj_mat_low_image)
    obj_mat_low_image = obj_mat_low_image.to(device, dtype=torch.bfloat16)
    mat_low_image = pipe.image_processor.preprocess(mat_low_image)
    mat_low_image = mat_low_image.to(device, dtype=torch.bfloat16)
    mat_image = pipe.image_processor.preprocess(mat_image)
    mat_image = mat_image.to(device, dtype=torch.bfloat16)
    mat_tiled_image = pipe.image_processor.preprocess(mat_tiled_image)
    mat_tiled_image = mat_tiled_image.to(device, dtype=torch.bfloat16)

    with torch.autocast(device.type), torch.inference_mode():
        obj_x0_src_denorm = pipe.vae.encode(obj_image).latent_dist.mode()
        obj_mat_low_x0_src_denorm = pipe.vae.encode(obj_mat_low_image).latent_dist.mode()
        mat_low_x0_src_denorm = pipe.vae.encode(mat_low_image).latent_dist.mode()
        mat_x0_src_denorm = pipe.vae.encode(mat_image).latent_dist.mode()
        mat_tiled_x0_src_denorm = pipe.vae.encode(mat_tiled_image).latent_dist.mode()

    obj_x0_src = (obj_x0_src_denorm - pipe.vae.config.shift_factor) * pipe.vae.config.scaling_factor
    obj_x0_src = obj_x0_src.to(device, dtype=torch.bfloat16)
    obj_mat_low_x0_src = (obj_mat_low_x0_src_denorm - pipe.vae.config.shift_factor) * pipe.vae.config.scaling_factor
    obj_mat_low_x0_src = obj_mat_low_x0_src.to(device, dtype=torch.bfloat16)
    mat_low_x0_src = (mat_low_x0_src_denorm - pipe.vae.config.shift_factor) * pipe.vae.config.scaling_factor
    mat_low_x0_src = mat_low_x0_src.to(device, dtype=torch.bfloat16)
    mat_x0_src = (mat_x0_src_denorm - pipe.vae.config.shift_factor) * pipe.vae.config.scaling_factor
    mat_x0_src = mat_x0_src.to(device, dtype=torch.bfloat16)
    mat_tiled_x0_src = (mat_tiled_x0_src_denorm - pipe.vae.config.shift_factor) * pipe.vae.config.scaling_factor
    mat_tiled_x0_src = mat_tiled_x0_src.to(device, dtype=torch.bfloat16)

    return obj_x0_src, obj_mat_low_x0_src, mat_low_x0_src, mat_x0_src, mat_tiled_x0_src, obj_mask, mat_mask
