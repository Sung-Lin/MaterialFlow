from pipeline.utils import pil_mask_to_packed_token_mask, calculate_shift, calc_v_flux, scale_noise

import numpy as np
from tqdm import tqdm

import torch

from diffusers.pipelines.stable_diffusion.pipeline_stable_diffusion import retrieve_timesteps

@torch.no_grad()
def MaterialFlowFLUX(
    pipe,
    scheduler,
    obj_x_src,
    obj_mat_low_x_src,
    mat_low_x_src,
    mat_x_src,
    obj_mask,
    mat_mask,
    opts,
):
    device = obj_x_src.device
    orig_height, orig_width = obj_x_src.shape[2] * pipe.vae_scale_factor // 2, obj_x_src.shape[3] * pipe.vae_scale_factor // 2
    num_channels_latents = pipe.transformer.config.in_channels // 4

    pipe.check_inputs(
        prompt=opts.obj_src_prompt,
        prompt_2=None,
        height=orig_height,
        width=orig_width,
        callback_on_step_end_tensor_inputs=None,
        max_sequence_length=512,
    )

    obj_x_src, obj_latent_src_image_ids = pipe.prepare_latents(
        batch_size= obj_x_src.shape[0],
        num_channels_latents=num_channels_latents,
        height=orig_height,
        width=orig_width,
        dtype=obj_x_src.dtype,
        device=obj_x_src.device,
        generator=None,
        latents=obj_x_src
    )
    obj_mat_low_x_src, obj_mat_low_latent_src_image_ids = pipe.prepare_latents(
        batch_size= obj_x_src.shape[0],
        num_channels_latents=num_channels_latents,
        height=orig_height,
        width=orig_width,
        dtype=obj_x_src.dtype,
        device=obj_x_src.device,
        generator=None,
        latents=obj_mat_low_x_src
    )
    mat_low_x_src, mat_low_latent_src_image_ids = pipe.prepare_latents(
        batch_size= obj_x_src.shape[0],
        num_channels_latents=num_channels_latents,
        height=orig_height,
        width=orig_width,
        dtype=obj_x_src.dtype,
        device=obj_x_src.device,
        generator=None,
        latents=mat_low_x_src
    )
    mat_x_src, mat_latent_src_image_ids = pipe.prepare_latents(
        batch_size= obj_x_src.shape[0],
        num_channels_latents=num_channels_latents,
        height=orig_height,
        width=orig_width,
        dtype=obj_x_src.dtype,
        device=obj_x_src.device,
        generator=None,
        latents=mat_x_src
    )

    obj_x_src_packed = pipe._pack_latents(obj_x_src, obj_x_src.shape[0], num_channels_latents, obj_x_src.shape[2], obj_x_src.shape[3])
    obj_mat_low_x_src_packed = pipe._pack_latents(obj_mat_low_x_src, obj_x_src.shape[0], num_channels_latents, obj_x_src.shape[2], obj_x_src.shape[3])
    mat_low_x_src_packed = pipe._pack_latents(mat_low_x_src, obj_x_src.shape[0], num_channels_latents, obj_x_src.shape[2], obj_x_src.shape[3])
    mat_x_src_packed = pipe._pack_latents(mat_x_src, obj_x_src.shape[0], num_channels_latents, obj_x_src.shape[2], obj_x_src.shape[3])
    obj_latent_tar_image_ids = obj_latent_src_image_ids
    obj_mat_low_latent_tar_image_ids = obj_mat_low_latent_src_image_ids
    mat_low_latent_tar_image_ids = mat_low_latent_src_image_ids
    mat_latent_tar_image_ids = mat_latent_src_image_ids

    obj_token_mask = pil_mask_to_packed_token_mask(
        obj_mask,
        pipe,
        x_src_packed=obj_x_src_packed,
        orig_h=orig_height, orig_w=orig_width,
        latent_h=obj_x_src.shape[2], latent_w=obj_x_src.shape[3],
        num_channels_latents=num_channels_latents,
    )
    mat_token_mask = pil_mask_to_packed_token_mask(
        mat_mask,
        pipe,
        x_src_packed=mat_x_src_packed,
        orig_h=orig_height, orig_w=orig_width,
        latent_h=obj_x_src.shape[2], latent_w=obj_x_src.shape[3],
        num_channels_latents=num_channels_latents,
    )

    sigmas = np.linspace(1.0, 1 / opts.T_steps, opts.T_steps)
    image_seq_len = obj_x_src_packed.shape[1]
    mu = calculate_shift(
        image_seq_len,
        scheduler.config.base_image_seq_len,
        scheduler.config.max_image_seq_len,
        scheduler.config.base_shift,
        scheduler.config.max_shift,
    )
    timesteps, T_steps = retrieve_timesteps(
        scheduler,
        opts.T_steps,
        device,
        timesteps=None,
        sigmas=sigmas,
        mu=mu,
    )
    pipe._num_timesteps = len(timesteps)

    (obj_src_prompt_embeds, obj_src_pooled_prompt_embeds, obj_src_text_ids,) = pipe.encode_prompt(
        prompt=opts.obj_src_prompt,
        prompt_2=None,
        device=device,
    )
    (obj_tar_prompt_embeds, obj_tar_pooled_prompt_embeds, obj_tar_text_ids,) = pipe.encode_prompt(
        prompt=opts.obj_tar_prompt,
        prompt_2=None,
        device=device,
    )
    (mat_src_prompt_embeds, mat_src_pooled_prompt_embeds, mat_src_text_ids,) = pipe.encode_prompt(
        prompt=opts.mat_src_prompt,
        prompt_2=None,
        device=device,
    )

    pipe._guidance_scale = opts.tar_guidance_scale
    if pipe.transformer.config.guidance_embeds:
        src_guidance = torch.tensor([opts.src_guidance_scale], device=device)
        src_guidance = src_guidance.expand(obj_x_src_packed.shape[0])
        tar_guidance = torch.tensor([opts.tar_guidance_scale], device=device)
        tar_guidance = tar_guidance.expand(obj_x_src_packed.shape[0])
    else:
        src_guidance = None
        tar_guidance = None

    obj_zt_edit = obj_x_src_packed.clone()
    obj_mat_low_zt_edit = obj_mat_low_x_src_packed.clone()
    mat_low_zt_edit = mat_low_x_src_packed.clone()
    mat_zt_edit = mat_x_src_packed.clone()

    for i, t in tqdm(enumerate(timesteps)):
        if T_steps - i > opts.n_max:
            continue

        scheduler._init_step_index(t)
        t_i = scheduler.sigmas[scheduler.step_index]
        if i < len(timesteps):
            t_im1 = scheduler.sigmas[scheduler.step_index + 1]
        else:
            t_im1 = t_i

        if T_steps - i > opts.n_min:
            V_delta_avg = torch.zeros_like(obj_x_src_packed)
            V_low_delta_avg = torch.zeros_like(obj_x_src_packed)
            V_mat_delta_avg = torch.zeros_like(mat_x_src_packed)

            for k in range(opts.n_avg):
                obj_fwd_noise = torch.randn_like(obj_x_src_packed).to(obj_x_src_packed.device)
                mat_fwd_noise = torch.randn_like(mat_x_src_packed).to(mat_x_src_packed.device)

                obj_zt_src = (1 - t_i) * obj_x_src_packed + (t_i) * obj_fwd_noise
                obj_mat_low_zt_src = (1 - t_i) * obj_mat_low_x_src_packed + (t_i) * obj_fwd_noise
                mat_low_zt_src = (1 - t_i) * mat_low_x_src_packed + (t_i) * mat_fwd_noise
                mat_zt_src = (1 - t_i) * mat_x_src_packed + (t_i) * mat_fwd_noise

                obj_zt_tar = obj_zt_edit + obj_zt_src - obj_x_src_packed
                obj_mat_low_zt_tar = obj_mat_low_zt_edit + obj_mat_low_zt_src - obj_mat_low_x_src_packed
                mat_low_zt_tar = mat_low_zt_edit + mat_low_zt_src - mat_low_x_src_packed
                mat_zt_tar = mat_zt_edit + mat_zt_src - mat_x_src_packed

                Vt_src = calc_v_flux(
                    pipe,
                    latents=obj_zt_src,
                    prompt_embeds=obj_src_prompt_embeds,
                    pooled_prompt_embeds=obj_src_pooled_prompt_embeds,
                    guidance=src_guidance,
                    text_ids=obj_src_text_ids,
                    latent_image_ids=obj_latent_src_image_ids,
                    t=t
                )

                Vt_tar = calc_v_flux(
                    pipe,
                    latents=obj_zt_tar,
                    prompt_embeds=obj_tar_prompt_embeds,
                    pooled_prompt_embeds=obj_tar_pooled_prompt_embeds,
                    guidance=tar_guidance,
                    text_ids=obj_tar_text_ids,
                    latent_image_ids=obj_latent_tar_image_ids,
                    t=t
                )
                Vt_obj_mat_low = calc_v_flux(
                    pipe,
                    latents=obj_mat_low_zt_tar,
                    prompt_embeds=obj_tar_prompt_embeds,
                    pooled_prompt_embeds=obj_tar_pooled_prompt_embeds,
                    guidance=src_guidance,
                    text_ids=obj_tar_text_ids,
                    latent_image_ids=obj_mat_low_latent_tar_image_ids,
                    t=t
                )
                Vt_mat_low = calc_v_flux(
                    pipe,
                    latents=mat_low_zt_tar,
                    prompt_embeds=mat_src_prompt_embeds,
                    pooled_prompt_embeds=mat_src_pooled_prompt_embeds,
                    guidance=tar_guidance,
                    text_ids=mat_src_text_ids,
                    latent_image_ids=mat_low_latent_tar_image_ids,
                    t=t
                )
                Vt_mat = calc_v_flux(
                    pipe,
                    latents=mat_zt_tar,
                    prompt_embeds=mat_src_prompt_embeds,
                    pooled_prompt_embeds=mat_src_pooled_prompt_embeds,
                    guidance=tar_guidance,
                    text_ids=mat_src_text_ids,
                    latent_image_ids=mat_latent_tar_image_ids,
                    t=t
                )

                V_delta_avg += (1/opts.n_avg) * (Vt_tar - Vt_src)

                V_low_delta_avg += (1/opts.n_avg) * (Vt_obj_mat_low - Vt_src)

                scale = torch.norm(obj_x_src_packed - obj_zt_src, dim=-1, keepdim=True) / (torch.norm(mat_x_src_packed - mat_zt_src, dim=-1, keepdim=True) + 1e-8)
                eps = 1e-8
                delta_mat = scale * (Vt_mat - Vt_mat_low)
                w = mat_token_mask.to(delta_mat.dtype)
                den = w.sum(dim=1, keepdim=True).clamp_min(eps)
                delta_mat_mean = (delta_mat * w).sum(dim=1, keepdim=True) / den
                V_mat_delta_avg += (1 / opts.n_avg) * delta_mat_mean

            obj_zt_edit = obj_zt_edit.to(torch.float32)

            V_mat_filled = obj_token_mask.to(V_mat_delta_avg.dtype) * V_mat_delta_avg
            obj_zt_edit = obj_zt_edit + (t_im1 - t_i) * (obj_token_mask * V_delta_avg + opts.alpha * obj_token_mask * V_low_delta_avg + opts.beta * V_mat_filled)

            obj_zt_edit = obj_zt_edit.to(V_delta_avg.dtype)

        else:
            if i == T_steps-opts.n_min:
                fwd_noise = torch.randn_like(obj_x_src_packed).to(obj_x_src_packed.device)
                obj_xt_src = scale_noise(scheduler, obj_x_src_packed, t, noise=fwd_noise)
                obj_xt_tar = obj_zt_edit + obj_xt_src - obj_x_src_packed

            Vt_tar = calc_v_flux(
                pipe,
                latents=obj_xt_tar,
                prompt_embeds=obj_tar_prompt_embeds,
                pooled_prompt_embeds=obj_tar_pooled_prompt_embeds,
                guidance=tar_guidance,
                text_ids=obj_tar_text_ids,
                latent_image_ids=obj_latent_tar_image_ids,
                t=t
            )

            obj_xt_tar = obj_xt_tar.to(torch.float32)

            prev_sample = obj_xt_tar + (t_im1 - t_i) * (Vt_tar)

            prev_sample = prev_sample.to(Vt_tar.dtype)

            if T_steps - i > 2:
                obj_xt_src_next = (t_im1 * fwd_noise + (1.0 - t_im1) * obj_x_src_packed).to(prev_sample.dtype)
                fg_mask = obj_token_mask.to(prev_sample.dtype)
                prev_sample = fg_mask * prev_sample + (1.0 - fg_mask) * obj_xt_src_next

            obj_xt_tar = prev_sample

    out = obj_zt_edit if opts.n_min == 0 else obj_xt_tar
    unpacked_out = pipe._unpack_latents(out, orig_height, orig_width, pipe.vae_scale_factor)

    return unpacked_out
