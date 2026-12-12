"""Dependency-light pixel geometry shared by the DINO 2D exporter and tests."""
from __future__ import annotations

import numpy as np


def processor_geometry(processor, image_height: int, image_width: int, grid: int) -> dict:
    """Mirror shortest-edge resize + center crop and expose patch dimensions."""
    shortest = int(processor.size["shortest_edge"])
    crop_h = int(processor.crop_size["height"])
    crop_w = int(processor.crop_size["width"])
    if image_height <= image_width:
        resized_h = shortest
        resized_w = int(image_width * shortest / image_height)
    else:
        resized_w = shortest
        resized_h = int(image_height * shortest / image_width)
    top = (resized_h - crop_h) // 2
    left = (resized_w - crop_w) // 2
    if crop_h % grid or crop_w % grid:
        raise RuntimeError(f"Crop {(crop_h, crop_w)} not divisible by patch grid {grid}")
    return {
        "resized_h": resized_h, "resized_w": resized_w,
        "crop_h": crop_h, "crop_w": crop_w, "top": top, "left": left,
        "patch_h": crop_h // grid, "patch_w": crop_w // grid,
    }


def depth_pixels_to_patch_ids(
    pixel_y: np.ndarray, pixel_x: np.ndarray, depth_shape: tuple,
    color_shape: tuple, geometry: dict, grid: int,
) -> np.ndarray:
    """Map depth-image pixel centers into DINO patch ids; cropped points become -1."""
    depth_h, depth_w = depth_shape
    color_h, color_w = color_shape
    color_x = (pixel_x.astype(np.float64) + 0.5) * color_w / depth_w - 0.5
    color_y = (pixel_y.astype(np.float64) + 0.5) * color_h / depth_h - 0.5
    crop_x = (color_x + 0.5) * geometry["resized_w"] / color_w - 0.5 - geometry["left"]
    crop_y = (color_y + 0.5) * geometry["resized_h"] / color_h - 0.5 - geometry["top"]
    patch_x = np.floor(crop_x / geometry["patch_w"]).astype(np.int64)
    patch_y = np.floor(crop_y / geometry["patch_h"]).astype(np.int64)
    valid = (patch_x >= 0) & (patch_x < grid) & (patch_y >= 0) & (patch_y < grid)
    result = np.full(pixel_x.shape, -1, dtype=np.int64)
    result[valid] = patch_y[valid] * grid + patch_x[valid]
    return result
