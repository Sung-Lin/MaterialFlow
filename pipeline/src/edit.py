from pipeline.utils import prepare_input_latents
from .MaterialFlow import MaterialFlowFLUX

from dataclasses import dataclass
import argparse
import yaml
from rembg import new_session

import torch

from diffusers import FluxPipeline

@dataclass
class SamplingOptions:
    obj_image_path: str
    mat_image_path: str
    obj_src_prompt: str
    obj_tar_prompt: str
    mat_src_prompt: str
    T_steps: int
    n_avg: int
    src_guidance_scale: float
    tar_guidance_scale: float
    size: int
    patch_size: int
    n_min: int
    n_max: int
    alpha: float
    beta: float

def build_sampling_options(config: dict) -> SamplingOptions:
    return SamplingOptions(
        obj_image_path="",
        mat_image_path="",
        obj_src_prompt="",
        obj_tar_prompt="",
        mat_src_prompt="",
        T_steps=config["T_steps"],
        n_avg=config["n_avg"],
        src_guidance_scale=config["src_guidance_scale"],
        tar_guidance_scale=config["tar_guidance_scale"],
        size=config["size"],
        patch_size=config["patch_size"],
        n_min=config["n_min"],
        n_max=config["n_max"],
        alpha=config["alpha"],
        beta=config["beta"],
    )

def parse_args():
    parser = argparse.ArgumentParser(description="MaterialFlow")
    parser.add_argument("--obj_image",      type=str, required=True, help="Path to the object image.")
    parser.add_argument("--mat_image",      type=str, required=True, help="Path to the material reference image.")
    parser.add_argument("--obj_src_prompt", type=str, required=True, help="Source prompt describing the object.")
    parser.add_argument("--obj_tar_prompt", type=str, required=True, help="Target prompt describing the object with new material.")
    parser.add_argument("--mat_src_prompt", type=str, required=True, help="Prompt describing the material image.")
    parser.add_argument("--config",         type=str, required=True, help="Path to the config yaml file.")
    parser.add_argument("--output",         type=str, default="output.png", help="Output image path.")
    parser.add_argument("--gpu_id",         type=int, default=0)
    return parser.parse_args()

def main(args):
    device = torch.device(f"cuda:{args.gpu_id}" if torch.cuda.is_available() else "cpu")
    torch.cuda.set_device(args.gpu_id)
    print(f"Using device: {device}")

    with open(args.config) as file:
        config = yaml.load(file, Loader=yaml.FullLoader)
    opts = build_sampling_options(config)
    opts.obj_image_path = args.obj_image
    opts.mat_image_path = args.mat_image
    opts.obj_src_prompt = args.obj_src_prompt
    opts.obj_tar_prompt = args.obj_tar_prompt
    opts.mat_src_prompt = args.mat_src_prompt

    pipe = FluxPipeline.from_pretrained("black-forest-labs/FLUX.1-dev", torch_dtype=torch.bfloat16)
    scheduler = pipe.scheduler
    pipe = pipe.to(device)
    print("Pipeline loaded.")

    rembg_session = new_session(
        providers=[
            ("CUDAExecutionProvider", {"device_id": args.gpu_id}),
            "CPUExecutionProvider",
        ]
    )

    obj_x0_src, obj_mat_low_x0_src, mat_low_x0_src, mat_x0_src, _, obj_mask, mat_mask = prepare_input_latents(
        pipe, device, opts, rembg_session=rembg_session
    )

    obj_x0_tar = MaterialFlowFLUX(
        pipe=pipe,
        scheduler=scheduler,
        obj_x_src=obj_x0_src,
        obj_mat_low_x_src=obj_mat_low_x0_src,
        mat_low_x_src=mat_low_x0_src,
        mat_x_src=mat_x0_src,
        obj_mask=obj_mask,
        mat_mask=mat_mask,
        opts=opts,
    )
    obj_x0_tar_denorm = (obj_x0_tar / pipe.vae.config.scaling_factor) + pipe.vae.config.shift_factor
    with torch.autocast(device.type), torch.inference_mode():
        obj_image_tar = pipe.vae.decode(obj_x0_tar_denorm, return_dict=False)[0]
    obj_image_tar = pipe.image_processor.postprocess(obj_image_tar)
    obj_image_tar[0].save(args.output)
    print(f"Saved to {args.output}")

if __name__ == "__main__":
    args = parse_args()
    main(args)
