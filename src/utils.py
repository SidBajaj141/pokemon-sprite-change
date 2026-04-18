"""
utils.py
--------
Utility functions for image I/O and preprocessing in the style-transfer pipeline.

Key responsibilities:
  - load_image  : Read an image from disk, resize to 256×256, and normalise
                  using ImageNet mean / std so it matches VGG-19's training distribution.
  - tensor_to_image : Reverse the normalisation and convert back to a PIL Image.
  - save_image      : Write the stylised tensor to disk as a PNG.
  - make_output_dir : Ensure the output directory exists.
"""

import os
from pathlib import Path
from typing import Union

from PIL import Image
import torch
import torchvision.transforms as T
import torchvision.transforms.functional as TF


# ─────────────────────────────────────────────────────────────────────────────
# ImageNet normalisation statistics
#   Mean and std used when VGG-19 was trained on ImageNet.
#   We MUST apply the same normalisation to our input images.
# ─────────────────────────────────────────────────────────────────────────────
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD  = (0.229, 0.224, 0.225)

IMAGE_SIZE = 256   # All images are resized to this square size


# ─────────────────────────────────────────────────────────────────────────────
# Pre-built transforms (reused across many calls for efficiency)
# ─────────────────────────────────────────────────────────────────────────────

# Forward transform: PIL Image  →  normalised tensor (1, 3, 256, 256)
_to_tensor = T.Compose([
    T.Resize((IMAGE_SIZE, IMAGE_SIZE)),    # Resize to 256×256
    T.ToTensor(),                          # [0, 255] uint8  →  [0.0, 1.0] float32
    T.Normalize(mean=IMAGENET_MEAN,        # Normalise per ImageNet statistics
                std=IMAGENET_STD),
])

# Inverse transform: normalised tensor  →  PIL Image  (for saving / display)
_inverse_normalize = T.Normalize(
    mean=[-m / s for m, s in zip(IMAGENET_MEAN, IMAGENET_STD)],
    std =[1.0 / s for s in IMAGENET_STD],
)


# ─────────────────────────────────────────────────────────────────────────────
# Public API
# ─────────────────────────────────────────────────────────────────────────────

def load_image(
    path  : Union[str, Path],
    device: torch.device,
) -> torch.Tensor:
    """
    Load a single image from disk and convert it into a normalised tensor.

    Steps:
      1. Open with PIL (handles JPEG, PNG, WebP, BMP …).
      2. Convert to RGB so we always get 3 channels (handles RGBA / grayscale).
      3. Resize to IMAGE_SIZE × IMAGE_SIZE.
      4. Convert to a float tensor in [0, 1].
      5. Normalise with ImageNet mean / std.
      6. Add batch dimension → (1, C, H, W).
      7. Move to the target device (CPU or GPU).

    Args:
        path   : Path to the image file on disk.
        device : torch.device – where to load the tensor.

    Returns:
        Tensor of shape (1, 3, IMAGE_SIZE, IMAGE_SIZE), dtype=float32.

    Raises:
        FileNotFoundError : If the image file does not exist.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Image not found: {path}")

    img = Image.open(path).convert("RGB")   # ensure 3-channel RGB
    tensor = _to_tensor(img)                # (3, H, W)
    tensor = tensor.unsqueeze(0)            # → (1, 3, H, W)
    return tensor.to(device)


def tensor_to_image(tensor: torch.Tensor) -> Image.Image:
    """
    Convert a normalised image tensor back to a PIL Image.

    Args:
        tensor : Tensor of shape (1, 3, H, W) or (3, H, W), dtype=float32,
                 normalised with ImageNet mean / std.

    Returns:
        PIL Image in RGB mode with pixel values clamped to [0, 255].
    """
    # Remove batch dimension if present
    t = tensor.clone().detach()
    if t.ndim == 4:
        t = t.squeeze(0)    # (3, H, W)

    # Move to CPU before converting to numpy / PIL
    t = t.cpu()

    # Reverse the ImageNet normalisation
    t = _inverse_normalize(t)

    # Clamp to [0, 1] – optimisation occasionally pushes values slightly out of range
    t = t.clamp(0.0, 1.0)

    # Convert to PIL Image  (TF.to_pil_image expects [0, 1] float tensor)
    return TF.to_pil_image(t)


def save_image(
    tensor    : torch.Tensor,
    save_path : Union[str, Path],
) -> None:
    """
    Convert a tensor to a PIL Image and save it to disk as PNG.

    Args:
        tensor    : Normalised image tensor (1, 3, H, W) or (3, H, W).
        save_path : Destination file path (e.g., 'outputs/result.png').
    """
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)   # create dirs if needed
    img = tensor_to_image(tensor)
    img.save(save_path, format="PNG")
    print(f"  [saved] -> {save_path}")


def make_output_dir(path: Union[str, Path] = "outputs") -> Path:
    """
    Create the output directory (and all intermediate directories) if it
    does not already exist.

    Args:
        path : Directory path to create. Defaults to 'outputs/'.

    Returns:
        The resolved Path object.
    """
    out = Path(path)
    out.mkdir(parents=True, exist_ok=True)
    return out


def clamp_image_tensor(tensor: torch.Tensor) -> torch.Tensor:
    """
    Clamp a normalised image tensor so that after inverse-normalisation
    the pixel values stay within [0, 1].

    This is applied to the *target* tensor at the end of each optimisation
    step to prevent it from drifting to unphysical values.

    Args:
        tensor : Normalised tensor of shape (1, 3, H, W).

    Returns:
        Clamped tensor (same shape, same device).
    """
    # Compute the valid range in *normalised* space for each channel
    # pixel_min = (0  - mean) / std ,  pixel_max = (1 - mean) / std
    mins = torch.tensor(
        [( 0.0 - m) / s for m, s in zip(IMAGENET_MEAN, IMAGENET_STD)],
        device=tensor.device,
    ).view(1, 3, 1, 1)

    maxs = torch.tensor(
        [( 1.0 - m) / s for m, s in zip(IMAGENET_MEAN, IMAGENET_STD)],
        device=tensor.device,
    ).view(1, 3, 1, 1)

    return tensor.clamp(mins, maxs)
