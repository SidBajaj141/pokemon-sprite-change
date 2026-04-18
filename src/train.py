import os
# Fix: Conda on Windows often ships two copies of the Intel OpenMP runtime
# (one from NumPy, one from PyTorch). Setting this env var before torch is
# imported suppresses the fatal error. Safe for development use.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

"""
train.py
--------
Main training / optimisation script for Neural Style Transfer.

Actual dataset layout (auto-detected):
    data/content/pokemon/pokemon/       ← PNG sprites  (1.png … 819.png)
    data/content/pokemon_jpg/pokemon_jpg/ ← JPG sprites (1.jpg … 819.jpg)
    data/style/                         ← style images (starry_night.png …)

Usage – single image:
    python src/train.py \
        --content data/content/pokemon/pokemon/25.png \
        --style   data/style/starry_night.png \
        --steps   300

Usage – batch (stylise every Pokémon in a folder):
    python src/train.py \
        --content-dir data/content/pokemon/pokemon \
        --style       data/style/starry_night.png \
        --steps       300 \
        --max 10

How style transfer works:
    1. Load a *content* image (Pokémon sprite).
    2. Load a *style*   image (the painting).
    3. Start with a *target* image initialised as a copy of the content image.
    4. Run an optimisation loop:
          - Forward-pass the target through the VGG-19 model.
          - Compute content loss  (target vs. content features at conv4_2).
          - Compute style   loss  (Gram matrices of target vs. style at conv1-5).
          - Compute total   loss  = α * content_loss + β * style_loss.
          - Back-propagate and update the *target pixels* (NOT the VGG weights).
    5. Save intermediate results every `--save-every` steps.
    6. Save the final stylised image to outputs/
"""

import argparse
import sys
from pathlib import Path

import torch

# ── Add project root to sys.path so we can import src.* ───────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.model import VGG19StyleTransfer   # noqa: E402
from src.utils import (                    # noqa: E402
    load_image,
    save_image,
    make_output_dir,
    clamp_image_tensor,
)


# ─────────────────────────────────────────────────────────────────────────────
# Supported image extensions
# ─────────────────────────────────────────────────────────────────────────────
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}


# ─────────────────────────────────────────────────────────────────────────────
# Default content folder – points to the actual Pokémon PNG dataset
# ─────────────────────────────────────────────────────────────────────────────
DEFAULT_CONTENT_DIR = "data/content/pokemon/pokemon"
DEFAULT_STYLE_IMG   = "data/style/starry_night.png"


# ─────────────────────────────────────────────────────────────────────────────
# CLI argument parser
# ─────────────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Neural Style Transfer – apply artistic style to Pokémon images.\n\n"
            "Single image mode:\n"
            "  python src/train.py --content data/content/pokemon/pokemon/25.png "
            "--style data/style/starry_night.png\n\n"
            "Batch mode (stylise a whole folder):\n"
            "  python src/train.py --content-dir data/content/pokemon/pokemon "
            "--style data/style/starry_night.png --max 10"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    # ── Input ──────────────────────────────────────────────────────────
    content_group = parser.add_mutually_exclusive_group()
    content_group.add_argument(
        "--content", type=str, default=None,
        help=(
            "Path to a single content image (e.g., data/content/pokemon/pokemon/25.png). "
            "Mutually exclusive with --content-dir."
        ),
    )
    content_group.add_argument(
        "--content-dir", type=str, default=None,
        metavar="DIR",
        help=(
            "Path to a directory of content images to stylise in batch mode "
            f"(default: {DEFAULT_CONTENT_DIR}). "
            "Mutually exclusive with --content."
        ),
    )
    parser.add_argument(
        "--style", type=str, default=DEFAULT_STYLE_IMG,
        help=f"Path to the style image (default: {DEFAULT_STYLE_IMG}).",
    )

    # ── Output ─────────────────────────────────────────────────────────
    parser.add_argument(
        "--output-dir", type=str, default="outputs",
        help="Directory where stylised images are saved (default: outputs/).",
    )

    # ── Optimisation ───────────────────────────────────────────────────
    parser.add_argument(
        "--steps", type=int, default=300,
        help="Number of optimisation outer steps (default: 300).",
    )
    parser.add_argument(
        "--content-weight", type=float, default=1.0,
        help="Weight α for the content loss (default: 1.0).",
    )
    parser.add_argument(
        "--style-weight", type=float, default=1e6,
        help="Weight β for the style loss (default: 1e6).",
    )
    parser.add_argument(
        "--lr", type=float, default=1.0,
        help="Learning rate for the LBFGS optimiser (default: 1.0).",
    )
    parser.add_argument(
        "--save-every", type=int, default=50,
        help="Save intermediate image every N steps (default: 50).",
    )

    # ── Batch control ──────────────────────────────────────────────────
    parser.add_argument(
        "--max", type=int, default=None,
        metavar="N",
        help="(Batch mode) Maximum number of images to process. Default: all.",
    )

    return parser.parse_args()


# ─────────────────────────────────────────────────────────────────────────────
# Core optimisation loop for a single image pair
# ─────────────────────────────────────────────────────────────────────────────

def stylise_one(
    content_path   : Path,
    style_img      : torch.Tensor,
    model          : VGG19StyleTransfer,
    device         : torch.device,
    output_dir     : Path,
    steps          : int,
    content_weight : float,
    style_weight   : float,
    save_every     : int,
    lr             : float,
    verbose        : bool = True,
) -> None:
    """
    Run style transfer on a single content image and save the result.

    Args:
        content_path   : Path to the content image file.
        style_img      : Pre-loaded, normalised style tensor (1, 3, 256, 256).
        model          : Shared VGG19StyleTransfer instance (already on device).
        device         : Target device.
        output_dir     : Directory where the final PNG is saved.
        steps          : Number of LBFGS outer iterations.
        content_weight : α for content loss.
        style_weight   : β for style loss.
        save_every     : How often to save intermediate images.
        lr             : LBFGS learning rate.
        verbose        : Print step-by-step loss values.
    """
    # ── Load content image ───────────────────────────────────────────
    content_img = load_image(content_path, device)   # (1, 3, 256, 256)

    # ── Set fixed content & style targets in the model ───────────────
    model.set_targets(content_img, style_img)
    model.train()

    # ── Initialise target as a copy of content (preserves structure) ─
    target_img = content_img.clone().requires_grad_(True)

    # ── LBFGS optimiser – operates on target *pixels* only ───────────
    # Industry standard (Gatys et al.): single optimiser.step() call with
    # max_iter=steps. LBFGS is a quasi-Newton method that performs its own
    # internal line search (calling closure multiple times per outer iteration).
    # Wrapping it in an outer Python loop with max_iter=1 degrades it to plain
    # gradient descent, wasting the benefit of using LBFGS over Adam/SGD.
    optimiser = torch.optim.LBFGS(
        params=[target_img],
        lr=lr,
        max_iter=steps,   # total closure-evaluation budget
        history_size=50,
    )

    # ── Intermediate output directory ────────────────────────────────
    stem = content_path.stem                         # e.g. "25"
    inter_dir = output_dir / "intermediate" / stem
    make_output_dir(inter_dir)

    step_counter = [0]

    def closure() -> torch.Tensor:
        step_counter[0] += 1
        step = step_counter[0]

        # Clamp pixels to valid normalised range before forward pass
        with torch.no_grad():
            target_img.data = clamp_image_tensor(target_img)

        optimiser.zero_grad()
        model(target_img)

        loss = model.total_loss(
            content_weight=content_weight,
            style_weight  =style_weight,
        )
        loss.backward()

        if verbose and (step % 10 == 0 or step == 1):
            print(
                f"  step {step:4d} |"
                f" content {model.content_loss.item():.4f} |"
                f" style {model.style_loss.item():.6f} |"
                f" total {loss.item():.4f}"
            )

        # Save intermediate snapshot
        if step % save_every == 0:
            save_image(target_img, inter_dir / f"step_{step:04d}.png")

        return loss

    # Single call — LBFGS handles all iterations internally with full line search
    optimiser.step(closure)

    # ── Final clamp & save ───────────────────────────────────────────
    with torch.no_grad():
        target_img.data = clamp_image_tensor(target_img)

    final_path = output_dir / f"{stem}_stylised.png"
    save_image(target_img, final_path)
    print(f"  Saved -> {final_path}\n")


# ─────────────────────────────────────────────────────────────────────────────
# Helpers – resolve content path list from args
# ─────────────────────────────────────────────────────────────────────────────

def resolve_content_images(args: argparse.Namespace) -> list[Path]:
    """
    Return a list of content image Paths based on CLI arguments.

    Priority:
      1. --content  : single image path
      2. --content-dir  : all images in that directory
      3. Default fallback : DEFAULT_CONTENT_DIR
    """
    if args.content:
        p = Path(args.content)
        if not p.exists():
            raise FileNotFoundError(f"Content image not found: {p}")
        return [p]

    # Resolve the directory to scan
    scan_dir = Path(args.content_dir) if args.content_dir else Path(DEFAULT_CONTENT_DIR)

    if not scan_dir.exists():
        raise FileNotFoundError(
            f"Content directory not found: {scan_dir}\n"
            f"  ↳ Expected layout: data/content/pokemon/pokemon/*.png\n"
            f"     or pass --content <image_path> for a single image."
        )

    # Collect all supported image files, sorted numerically where possible
    images = sorted(
        [f for f in scan_dir.iterdir() if f.suffix.lower() in IMAGE_EXTENSIONS],
        key=lambda f: (
            int(f.stem.split("-")[0]) if f.stem.split("-")[0].isdigit() else f.stem
        ),
    )

    if not images:
        raise ValueError(f"No images found in {scan_dir}")

    # Optionally cap the number of images
    if args.max is not None:
        images = images[: args.max]

    return images


# ─────────────────────────────────────────────────────────────────────────────
# Main entry point
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    args = parse_args()

    # ── Device selection ─────────────────────────────────────────────
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("\n[Style Transfer] Pokemon Neural Style Transfer")
    print(f"  Device         : {device}")
    print(f"  Steps          : {args.steps}")
    print(f"  Content weight : {args.content_weight}")
    print(f"  Style weight   : {args.style_weight}\n")

    # ── Resolve content image list ───────────────────────────────────
    content_images = resolve_content_images(args)
    print(f"  Content images : {len(content_images)} file(s)")

    # ── Load style image ONCE (reused for every content image) ───────
    style_path = Path(args.style)
    if not style_path.exists():
        raise FileNotFoundError(
            f"Style image not found: {style_path}\n"
            f"  ↳ Place a painting/texture in data/style/ and pass --style <path>"
        )
    print(f"  Style image    : {style_path}\n")
    style_img = load_image(style_path, device)   # (1, 3, 256, 256)

    # ── Build VGG-19 ONCE (very expensive; reused for all images) ────
    print("  Building VGG-19 model...")
    model = VGG19StyleTransfer(device)

    # ── Prepare output directory ────────────────────────────────────
    output_dir = Path(args.output_dir)
    make_output_dir(output_dir)

    # ── Process each content image ───────────────────────────────────
    for i, content_path in enumerate(content_images, start=1):
        print(f"\n  [{i}/{len(content_images)}] Processing: {content_path.name}")
        stylise_one(
            content_path   = content_path,
            style_img      = style_img,
            model          = model,
            device         = device,
            output_dir     = output_dir,
            steps          = args.steps,
            content_weight = args.content_weight,
            style_weight   = args.style_weight,
            save_every     = args.save_every,
            lr             = args.lr,
            verbose        = True,
        )

    print(f"\n  Done! Results saved in -> {output_dir}/\n")


if __name__ == "__main__":
    main()
