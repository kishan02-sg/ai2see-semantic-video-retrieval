import math

import numpy as np
from PIL import Image, ImageOps


VIEW_NAMES = {
    "center": ("center",),
    "letterbox": ("full",),
    "tiles": ("full", "top-left", "top-right", "bottom-left", "bottom-right"),
}
DEFAULT_VIEW_STRATEGY = "letterbox"
TILE_OVERLAP = 0.20
# CLIP's RGB channel means in byte space, so padded pixels normalize near zero.
PADDING_RGB = (123, 117, 104)


def letterbox(image, size):
    return ImageOps.pad(
        image, (size, size), method=Image.Resampling.BICUBIC, color=PADDING_RGB
    )


def center_crop_box(width, height, size):
    """Map CLIP's shortest-edge resize and center crop to source pixels."""
    shortest = min(width, height)
    resized_w = int(size * width / shortest)
    resized_h = int(size * height / shortest)
    left = (resized_w - size) // 2
    top = (resized_h - size) // 2
    return (
        math.floor(left * width / resized_w),
        math.floor(top * height / resized_h),
        math.ceil((left + size) * width / resized_w),
        math.ceil((top + size) * height / resized_h),
    )


def tile_boxes(width, height):
    """Return the four source boxes with overlap relative to each tile."""
    tile_w = math.ceil(width / (2 - TILE_OVERLAP))
    tile_h = math.ceil(height / (2 - TILE_OVERLAP))
    return tuple(
        (left, top, left + tile_w, top + tile_h)
        for top in (0, height - tile_h)
        for left in (0, width - tile_w)
    )


def frame_views(image, strategy, size):
    width, height = image.size
    if strategy == "center":
        # Let the pretrained processor reproduce its own resize and center crop.
        return [(center_crop_box(width, height, size), image)]

    views = [((0, 0, width, height), letterbox(image, size))]
    if strategy == "tiles":
        views.extend((box, letterbox(image.crop(box), size)) for box in tile_boxes(width, height))
    return views


def max_over_views(scores):
    """Return the best score and view column for each frame."""
    winners = scores.argmax(axis=1)
    return scores[np.arange(len(scores)), winners], winners
