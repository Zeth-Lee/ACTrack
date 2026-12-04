
import numpy as np
import torch
from torch.nn import functional as F


def siamfc_params(box, size, factor, *, min_size=0):
    wh = np.maximum(box[2:] - box[:2], min_size)
    area = np.prod(wh + (factor - 1.0) * wh.mean())
    scale = np.repeat(np.sqrt(size**2 / area), 2)
    return scale, size / 2.0 - (box[:2] + box[2:]) / 2.0 * scale


def region_params(box, size):
    scale = size / (box[2:] - box[:2])
    return scale, -box[:2] * scale


def _rasterize(box):
    return np.floor(box + (0, 0, 1 - 1e-4, 1 - 1e-4))


def crop(image, size, params, mean):
    """Return the crop and its pixel-aligned coordinate transform."""
    scale, translation = params
    height, width = image.shape[-2:]
    limits = (width, height, width, height)
    dst = _rasterize(np.clip(np.asarray((0, 0, width, height)) * np.tile(scale, 2)
                             + np.tile(translation, 2), 0, size))
    inv_scale = 1.0 / scale
    inv_translation = -translation / scale
    src = np.clip(_rasterize(dst * np.tile(inv_scale, 2) + np.tile(inv_translation, 2)), 0, limits)
    x0, y0, x1, y1 = src.astype(int)
    u0, v0, u1, v1 = dst.astype(int)
    out = mean[:, None, None].expand(-1, size, size).clone()
    if x1 > x0 and y1 > y0 and u1 > u0 and v1 > v0:
        out[:, v0:v1, u0:u1] = F.interpolate(
            image[None, :, y0:y1, x0:x1], (v1 - v0, u1 - u0), mode="bilinear", align_corners=False,
        )[0]
        scale = (dst[2:] - dst[:2]).astype(np.float32) / (src[2:] - src[:2]).astype(np.float32)
        translation = dst[:2].astype(np.float32) - src[:2].astype(np.float32) * scale
    return out.unsqueeze(0), (scale, translation)


def template_mask(box, params, size, stride, device):
    scale, translation = params
    grid = size // stride
    box = np.clip(box * np.tile(scale, 2) + np.tile(translation, 2), 0, size) / stride
    x0, y0, x1, y1 = _rasterize(box).astype(int)
    if x1 <= x0 or y1 <= y0:
        x0 = y0 = 0
        x1 = y1 = grid
    mask = torch.zeros((1, grid, grid), dtype=torch.long, device=device)
    mask[:, y0:y1, x0:x1] = 1
    return mask
