from PIL import Image
import numpy as np

import torch
from torchvision.transforms.functional import to_tensor

def fit_center_crop(img: Image.Image, target_wh: tuple[int, int]) -> Image.Image:
    tw, th = target_wh
    w, h = img.size

    scale = max(tw / w, th / h)
    nw, nh = int(round(w * scale)), int(round(h * scale))
    img = img.resize((nw, nh), Image.BICUBIC)

    left = (nw - tw) // 2
    top  = (nh - th) // 2
    
    return img.crop((left, top, left + tw, top + th))

def center_box_mask(h: int, w: int, box_ratio: float = 0.6) -> np.ndarray:
    box_ratio = float(np.clip(box_ratio, 0.05, 1.0))
    bh = int(round(h * box_ratio))
    bw = int(round(w * box_ratio))

    y0 = (h - bh) // 2
    x0 = (w - bw) // 2
    y1 = y0 + bh
    x1 = x0 + bw

    m = np.zeros((h, w), dtype=np.uint8)
    m[y0:y1, x0:x1] = 1
    
    return m

def extract_material_patch_centroid(
    mat_pil: Image.Image,
    mat_mask_bin: np.ndarray,
    patch_size: int = 256,
) -> np.ndarray:
    mat_np = np.array(mat_pil)
    H, W = mat_mask_bin.shape
    half = patch_size // 2

    fg_ys, fg_xs = np.where(mat_mask_bin > 0.5)
    if len(fg_ys) == 0:
        cx, cy = W // 2, H // 2
    else:
        cx, cy = int(fg_xs.mean()), int(fg_ys.mean())

    x0 = int(np.clip(cx - half, 0, W - patch_size))
    y0 = int(np.clip(cy - half, 0, H - patch_size))
    x1, y1 = x0 + patch_size, y0 + patch_size

    patch_img  = mat_np[y0:y1, x0:x1]
    
    return patch_img

def make_tiled_material_images(
    patch_img: np.ndarray,
    H: int = 1024,
    W: int = 1024,
) -> Image.Image:
    ph, pw = patch_img.shape[:2]
    n_h = (H + ph - 1) // ph
    n_w = (W + pw - 1) // pw
    mat_tiled_np  = np.tile(patch_img, (n_h, n_w, 1))[:H, :W]

    return mat_tiled_np

def pil_mask_to_packed_token_mask(
    mask_pil: Image.Image,
    pipe,
    x_src_packed: torch.Tensor,
    orig_h: int, orig_w: int,
    latent_h: int, latent_w: int,
    num_channels_latents: int = 16,
) -> torch.Tensor:
    device = x_src_packed.device
    dtype = x_src_packed.dtype
    B = x_src_packed.shape[0]

    mask = mask_pil.convert("L")
    mask = mask.crop((0, 0, orig_w - orig_w % 16, orig_h - orig_h % 16))
    mask = mask.resize((latent_w, latent_h), resample=Image.BILINEAR)

    mask_t = to_tensor(mask)[None, ...].to(device=device, dtype=dtype)

    mask_latents = mask_t.repeat(B, num_channels_latents, 1, 1)

    mask_packed = pipe._pack_latents(mask_latents, B, num_channels_latents, latent_h, latent_w)

    token_mask = mask_packed.mean(dim=-1, keepdim=True)

    return token_mask