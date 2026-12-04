"""Image preprocessing and realistic degradations.

The same degradation functions are used for training augmentation and for the
robustness evaluation, so "JPEG q=50" means exactly the same thing in both.
"""

from __future__ import annotations

import io
import random
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np
import torch
from PIL import Image, ImageEnhance, ImageFilter
from torchvision import transforms

# OpenAI CLIP normalisation, as used by UnivFD for every CLIP architecture.
CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)

_RESAMPLE = (Image.BILINEAR, Image.BICUBIC, Image.LANCZOS, Image.BOX)


# ---------------------------------------------------------------------------
# Deterministic degradations (PIL in, PIL out)
# ---------------------------------------------------------------------------

def jpeg_compress(image: Image.Image, quality: int) -> Image.Image:
    buffer = io.BytesIO()
    image.convert("RGB").save(buffer, format="JPEG", quality=int(quality))
    buffer.seek(0)
    with Image.open(buffer) as compressed:
        return compressed.convert("RGB")


def gaussian_blur(image: Image.Image, sigma: float) -> Image.Image:
    if sigma <= 0:
        return image
    return image.filter(ImageFilter.GaussianBlur(radius=float(sigma)))


def gaussian_noise(image: Image.Image, std: float, rng: np.random.Generator | None = None) -> Image.Image:
    """Additive Gaussian noise, ``std`` in 0-255 pixel units."""
    if std <= 0:
        return image
    rng = rng or np.random.default_rng()
    array = np.asarray(image.convert("RGB"), dtype=np.float32)
    array = array + rng.normal(0.0, float(std), size=array.shape).astype(np.float32)
    return Image.fromarray(np.clip(array, 0, 255).round().astype(np.uint8))


def rescale(image: Image.Image, scale: float, resample: int = Image.BICUBIC) -> Image.Image:
    width, height = image.size
    new_size = (max(1, round(width * scale)), max(1, round(height * scale)))
    if new_size == image.size:
        return image
    return image.resize(new_size, resample=resample)


def resize_shorter_side(image: Image.Image, target: int, resample: int = Image.BICUBIC) -> Image.Image:
    width, height = image.size
    scale = target / min(width, height)
    return rescale(image, scale, resample)


def ensure_min_side(image: Image.Image, min_side: int) -> Image.Image:
    """Upscale so the crop never needs zero padding (padding is a spurious cue)."""
    if min(image.size) >= min_side:
        return image
    return resize_shorter_side(image, min_side, Image.BICUBIC)


# ---------------------------------------------------------------------------
# Training augmentation
# ---------------------------------------------------------------------------

class RealisticDegradation:
    """Random, social-media-like degradation applied identically to both classes."""

    def __init__(self, cfg: dict[str, Any]) -> None:
        self.cfg = cfg

    def __call__(self, image: Image.Image) -> Image.Image:
        cfg = self.cfg
        if random.random() < cfg["rescale_probability"]:
            low, high = cfg["rescale_range"]
            image = rescale(image, random.uniform(low, high), random.choice(_RESAMPLE))
        if random.random() < cfg["color_probability"]:
            image = ImageEnhance.Brightness(image).enhance(1 + random.uniform(-cfg["brightness"], cfg["brightness"]))
            image = ImageEnhance.Contrast(image).enhance(1 + random.uniform(-cfg["contrast"], cfg["contrast"]))
        if random.random() < cfg["blur_probability"]:
            image = gaussian_blur(image, random.uniform(*cfg["blur_sigma"]))
        if random.random() < cfg["noise_probability"]:
            image = gaussian_noise(image, random.uniform(*cfg["noise_std"]))
        if random.random() < cfg["jpeg_probability"]:
            low, high = cfg["jpeg_quality"]
            image = jpeg_compress(image, random.randint(int(low), int(high)))
        return image


class EnsureMinSide:
    def __init__(self, min_side: int) -> None:
        self.min_side = min_side

    def __call__(self, image: Image.Image) -> Image.Image:
        return ensure_min_side(image, self.min_side)


def build_clip_transform(cfg: dict[str, Any], training: bool) -> Callable[[Image.Image], torch.Tensor]:
    """UnivFD/CLIP transform. Eval = (upscale if tiny) -> CenterCrop(224), as in UnivFD validate.py."""
    crop = int(cfg["preprocessing"]["crop_size"])
    steps: list[Callable] = []
    if training:
        steps.append(RealisticDegradation(cfg["augmentation"]))
    if cfg["preprocessing"].get("upscale_small_images", True):
        steps.append(EnsureMinSide(crop))
    if training:
        steps.append(transforms.RandomCrop(crop, pad_if_needed=True, padding_mode="reflect"))
        if cfg["augmentation"].get("horizontal_flip", True):
            steps.append(transforms.RandomHorizontalFlip())
    else:
        steps.append(transforms.CenterCrop(crop))
    steps += [transforms.ToTensor(), transforms.Normalize(CLIP_MEAN, CLIP_STD)]
    return transforms.Compose(steps)


def multi_crop_views(image: Image.Image, crop: int, grid: int = 3,
                     min_side_factor: float = 1.5) -> list[tuple[str, Image.Image]]:
    """Views of a large image for multi-crop inference.

    The eval transform looks at one ``crop`` x ``crop`` centre square, which for
    a 1000+ px image is a few percent of the picture, and the answer then
    depends on what happens to be in the middle. For such images this returns:

    * ``"whole"``: the image shrunk so its shorter side is ``crop`` (closest to
      the ~200 px images the detector was trained on), and
    * ``"tile_x_y"``: up to ``grid`` x ``grid`` native-resolution crops spread
      evenly over the image (fine detail where generator traces live).

    Images whose shorter side is below ``min_side_factor * crop`` get the usual
    single centre view, so small images behave exactly as during calibration.
    """
    width, height = image.size
    if min(width, height) < min_side_factor * crop:
        return [("center", image)]
    views = [("whole", resize_shorter_side(image, crop))]
    nx, ny = min(grid, -(-width // crop)), min(grid, -(-height // crop))
    xs = np.linspace(0, width - crop, nx).round().astype(int)
    ys = np.linspace(0, height - crop, ny).round().astype(int)
    for y in ys:
        for x in xs:
            views.append((f"tile_{x}_{y}", image.crop((int(x), int(y), int(x) + crop, int(y) + crop))))
    return views


# ---------------------------------------------------------------------------
# Robustness perturbations for evaluation
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Perturbation:
    name: str
    kind: str
    value: float

    def __call__(self, image: Image.Image) -> Image.Image:
        if self.kind == "jpeg":
            return jpeg_compress(image, int(self.value))
        if self.kind == "resize":
            return rescale(image, self.value, Image.BILINEAR)
        if self.kind == "blur":
            return gaussian_blur(image, self.value)
        if self.kind == "noise":
            # deterministic per image size so every model sees identical noise
            seed = (image.size[0] * 7919 + image.size[1] * 104729 + int(self.value * 1000)) % 2**32
            return gaussian_noise(image, self.value, np.random.default_rng(seed))
        if self.kind == "resolution":
            return resize_shorter_side(image, int(self.value), Image.BICUBIC)
        raise ValueError(f"Unknown perturbation kind {self.kind}")


def robustness_suite(cfg: dict[str, Any]) -> list[Perturbation]:
    rob = cfg["evaluation"]["robustness"]
    suite: list[Perturbation] = []
    suite += [Perturbation(f"jpeg_q{int(q)}", "jpeg", q) for q in rob.get("jpeg_quality", [])]
    suite += [Perturbation(f"resize_x{s}", "resize", s) for s in rob.get("resize_scale", [])]
    suite += [Perturbation(f"blur_s{s}", "blur", s) for s in rob.get("blur_sigma", [])]
    suite += [Perturbation(f"noise_s{s}", "noise", s) for s in rob.get("noise_std", [])]
    suite += [Perturbation(f"short_side_{int(r)}", "resolution", r) for r in rob.get("resolution_shorter_side", [])]
    return suite


def load_rgb(path: str) -> Image.Image:
    with Image.open(path) as image:
        image.load()
        if image.mode in ("RGBA", "LA", "P"):
            # composite transparency on white rather than black
            rgba = image.convert("RGBA")
            background = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
            return Image.alpha_composite(background, rgba).convert("RGB")
        return image.convert("RGB")

