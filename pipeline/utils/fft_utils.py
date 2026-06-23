from .image_utils import center_box_mask, extract_material_patch_centroid, make_tiled_material_images

import numpy as np
from skimage import color
from skimage.color import rgb2lab, lab2rgb
import cv2
from rembg import remove
from PIL import Image

def rgb_to_hsv_np(rgb: np.ndarray):
    hsv = color.rgb2hsv(rgb)
    return hsv[..., 0], hsv[..., 1], hsv[..., 2]

def luminance(rgb: np.ndarray) -> np.ndarray:
    return color.rgb2gray(rgb)

def estimate_representative_color(
    low_rgb: np.ndarray,
    mask_bin: np.ndarray,
    chroma_floor: float = 1.0,
    lightness_floor: float = 5.0,
) -> np.ndarray:
    fg = mask_bin > 0.5
    if fg.sum() == 0:
        return np.array([0.5, 0.5, 0.5], dtype=np.float32)

    lab = rgb2lab(low_rgb)

    lab_fg = lab[fg]
    L = lab_fg[:, 0]
    a = lab_fg[:, 1]
    b = lab_fg[:, 2]
    C = np.sqrt(a**2 + b**2)
    w = np.maximum(C, chroma_floor) * np.maximum(L, lightness_floor)

    rep_lab = (lab_fg * w[:, None]).sum(axis=0) / (w.sum() + 1e-8)

    rep_rgb = lab2rgb(rep_lab[None, None, :])[0, 0]

    return np.clip(rep_rgb.astype(np.float32), 0.0, 1.0)

def build_masked_image(
    image: Image.Image,
    session,
    thr: float = 0.5,
    min_ratio: float = 0.05,
    box_ratio: float = 0.6,
    kernel_size: int = 7,
    iters: int = 1,
):
    mask_pil = remove(image, session=session, only_mask=True)
    mask = np.array(mask_pil).astype(np.float32) / 255.0
    mask_bin = (mask >= thr).astype(np.float32)

    area_ratio = mask_bin.mean()
    if area_ratio < min_ratio:
        H, W = mask_bin.shape
        mask_bin = center_box_mask(H, W, box_ratio=box_ratio)

    kernel = np.ones((kernel_size, kernel_size), np.uint8)
    mask_bin = cv2.dilate(mask_bin.astype(np.uint8), kernel, iterations=iters)
    mask_bin = mask_bin.astype(np.float32)

    img = np.array(image).astype(np.float32) / 255.0
    masked_img = img * mask_bin[..., None]

    return mask_pil, mask_bin, img, masked_img

def fft_low_component(masked_rgb: np.ndarray, radius: int) -> np.ndarray:
    H, W, C = masked_rgb.shape
    yy, xx = np.ogrid[:H, :W]
    cy, cx = H // 2, W // 2
    dist = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
    low_mask = (dist <= radius).astype(np.float32)

    low = np.zeros_like(masked_rgb, dtype=np.float32)
    for ch in range(C):
        F = np.fft.fft2(masked_rgb[..., ch])
        F_shift = np.fft.fftshift(F)
        F_low = F_shift * low_mask
        low_spatial = np.fft.ifft2(np.fft.ifftshift(F_low)).real
        low[..., ch] = low_spatial

    return np.clip(low, 0.0, 1.0)

def low_frequency_component(
    obj_image: Image.Image,
    mat_image: Image.Image,
    opts,
    session,
    min_ratio: float = 0.15,
    thr: float = 0.5,
    base: float = 0.2,
    gain: float = 0.8,
):
    _, mat_mask_bin, mat_img, mat_masked = build_masked_image(
        mat_image,
        session=session,
        thr=thr,
        min_ratio=min_ratio,
        box_ratio=0.6,
        kernel_size=7,
        iters=1,
    )

    obj_mask_pil, obj_mask_bin, obj_img, obj_masked = build_masked_image(
        obj_image,
        session=session,
        thr=thr,
        min_ratio=min_ratio,
        box_ratio=0.6,
        kernel_size=7,
        iters=1,
    )

    H, W = mat_img.shape[:2]
    cutoff_radius = max(4, int(round(0.03 * min(H, W))))

    mat_low_rgb = fft_low_component(mat_masked, radius=cutoff_radius)
    obj_low_rgb = fft_low_component(obj_masked, radius=cutoff_radius)
    mat_rep_rgb = estimate_representative_color(mat_low_rgb, mat_mask_bin)

    mat_fg = mat_mask_bin > 0.5
    obj_fg = obj_mask_bin > 0.5

    mat_lum = luminance(mat_low_rgb)
    mat_lum_fg = mat_lum[mat_fg]
    if mat_lum_fg.size > 0:
        mat_lum_norm = (mat_lum - mat_lum_fg.min()) / (mat_lum_fg.max() - mat_lum_fg.min() + 1e-8)
    else:
        mat_lum_norm = np.zeros_like(mat_lum)
    mat_lum_norm = np.clip(mat_lum_norm, 0.0, 1.0)
    mat_tinted = mat_rep_rgb[None, None, :] * (base + gain * mat_lum_norm[..., None])
    mat_recolored = mat_img.copy()
    mat_recolored[mat_fg] = np.clip(mat_tinted[mat_fg], 0.0, 1.0)
    obj_lum = luminance(obj_low_rgb)
    obj_lum_fg = obj_lum[obj_fg]
    if obj_lum_fg.size > 0:
        obj_lum_norm = (obj_lum - obj_lum_fg.min()) / (obj_lum_fg.max() - obj_lum_fg.min() + 1e-8)
    else:
        obj_lum_norm = np.zeros_like(obj_lum)
    obj_lum_norm = np.clip(obj_lum_norm, 0.0, 1.0)
    obj_tinted = mat_rep_rgb[None, None, :] * (base + gain * obj_lum_norm[..., None])
    obj_recolored = obj_img.copy()
    obj_recolored[obj_fg] = np.clip(obj_tinted[obj_fg], 0.0, 1.0)

    mat_patch = extract_material_patch_centroid(mat_image, mat_mask_bin, opts.patch_size)
    mat_tiled_np = make_tiled_material_images(mat_patch, H, W)
    mat_tiled = obj_img.copy()
    mat_tiled[obj_fg] = mat_tiled_np[obj_fg].astype(np.float32) / 255.0

    mat_recolored_pil = Image.fromarray((mat_recolored * 255).astype(np.uint8))
    obj_recolored_pil = Image.fromarray((obj_recolored * 255).astype(np.uint8))
    mat_tiled_pil = Image.fromarray((mat_tiled * 255).astype(np.uint8))

    return obj_recolored_pil, mat_recolored_pil, mat_tiled_pil, obj_mask_pil
