# 🎨 Pokémon Neural Style Transfer

> Apply **artistic style transfer** to Pokémon images using a pre-trained **VGG-19** network and PyTorch — no training required.

---

## 📖 How It Works

Neural Style Transfer (Gatys et al., 2015) extracts:
- **Content representation** from a deep VGG-19 layer (`conv4_2`) — captures the Pokémon's structure.
- **Style representation** from multiple shallow layers (`conv1_1 → conv5_1`) via **Gram matrices** — captures texture, colours, and artistic patterns.

A target image (initially a copy of the content) is iteratively optimised so that its content matches the Pokémon and its style matches the painting.

```
Total Loss = α × Content Loss + β × Style Loss
```

---

## 📂 Project Structure

```
pokemon-style-transfer/
│
├── data/
│   ├── content/
│   │   ├── pokemon/pokemon/          ← 819 PNG sprites  (1.png … 819.png)
│   │   └── pokemon_jpg/pokemon_jpg/  ← 819 JPG sprites  (1.jpg … 819.jpg)
│   └── style/
│       └── starry_night.png          ← Generated Van-Gogh-style painting
│
├── outputs/                          ← Final stylised images saved here
│   └── intermediate/<stem>/          ← Progress snapshots every N steps
│
├── src/
│   ├── model.py        ← VGG-19 extractor, Content Loss, Style Loss, Gram matrix
│   ├── utils.py        ← Image loading, normalisation, save utilities
│   └── train.py        ← CLI entry point (single-image & batch mode)
│
├── requirements.txt
└── README.md
```

---

## ⚙️ Setup

### 1 — Clone / navigate to the project

```bash
cd pokemon-style-transfer
```

### 2 — Create a virtual environment (recommended)

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# macOS / Linux
source venv/bin/activate
```

### 3 — Install dependencies

```bash
pip install -r requirements.txt
```

> **GPU users:** if you have CUDA installed, PyTorch will automatically use it.  
> No code changes are needed — the script uses `torch.device("cuda" if torch.cuda.is_available() else "cpu")`.

---

## 🖼️ Adding Images

### Content images (Pokémon sprites) — already added ✅

The dataset lives in two nested folders (as downloaded from Kaggle):
```
data/content/pokemon/pokemon/       ← 819 PNG sprites  (1.png … 819.png)
data/content/pokemon_jpg/pokemon_jpg/ ← 819 JPG sprites (1.jpg … 819.jpg)
```

The script uses the **PNG folder** by default. Pass `--content-dir` to target either.

### Style images — already added ✅

A Van-Gogh-style watercolour painting was generated and placed at:
```
data/style/starry_night.png
```

To add more styles, drop any `.jpg` / `.png` painting into `data/style/` and  
pass the path with `--style data/style/<your_style>.jpg`.

Other good styles to try:
- Monet / Impressionist paintings
- Ukiyo-e woodblock prints
- Abstract expressionism textures

---

## 🚀 Running Style Transfer

### Single image (by Pokédex number)

```bash
# Stylise Pikachu (#25) using the included Starry Night style
python src/train.py \
    --content data/content/pokemon/pokemon/25.png \
    --style   data/style/starry_night.png \
    --steps   300
```

### Batch mode — stylise multiple Pokémon at once

```bash
# Stylise the first 10 Pokémon (sorted numerically)
python src/train.py \
    --content-dir data/content/pokemon/pokemon \
    --style       data/style/starry_night.png \
    --steps       300 \
    --max         10

# Stylise ALL 819 Pokémon (long-running!)
python src/train.py \
    --content-dir data/content/pokemon/pokemon \
    --style       data/style/starry_night.png \
    --steps       300

# Use the JPG dataset instead
python src/train.py \
    --content-dir data/content/pokemon_jpg/pokemon_jpg \
    --style       data/style/starry_night.png \
    --steps       300 --max 5
```

---

### CLI argument reference

| Argument | Default | Description |
|---|---|---|
| `--content` | *(none)* | Single content image path (mutually exclusive with `--content-dir`) |
| `--content-dir` | `data/content/pokemon/pokemon` | Folder of images for batch mode |
| `--style` | `data/style/starry_night.png` | Path to the style (painting) image |
| `--output-dir` | `outputs/` | Directory where results are saved |
| `--steps` | `300` | Number of optimisation outer steps |
| `--content-weight` | `1.0` | α — weight of the content loss |
| `--style-weight` | `1e6` | β — weight of the style loss |
| `--save-every` | `50` | Save intermediate image every N steps |
| `--lr` | `1.0` | Learning rate for LBFGS |
| `--max` | *(all)* | (Batch mode) Cap the number of images to process |

---

## 🎛️ Tuning Tips

| Goal | Adjust |
|---|---|
| Keep more Pokémon structure | Increase `--content-weight` or decrease `--style-weight` |
| Apply stronger artistic texture | Decrease `--content-weight` or increase `--style-weight` |
| Faster preview | Use `--steps 50` |
| High-quality result | Use `--steps 500` |

---

## 📤 Outputs

| Path | Contents |
|---|---|
| `outputs/result.png` | Final stylised Pokémon image |
| `outputs/intermediate/step_XXXX.png` | Progress snapshots every `--save-every` steps |

---

## 🧪 Architecture Overview

```
VGG-19 (frozen weights)
    │
    ├── conv1_1  → StyleLoss (Gram matrix MSE)
    ├── conv2_1  → StyleLoss
    ├── conv3_1  → StyleLoss
    ├── conv4_1  → StyleLoss
    ├── conv4_2  → ContentLoss (feature MSE)
    └── conv5_1  → StyleLoss

Target image pixels are optimised directly using LBFGS.
```

---

## 📦 Dependencies

| Package | Purpose |
|---|---|
| `torch` | Tensor computation, autograd, LBFGS |
| `torchvision` | Pretrained VGG-19, image transforms |
| `Pillow` | Image I/O |
| `numpy` | Numerical utilities |

---

## 📚 References

- Gatys, L. A., Ecker, A. S., & Bethge, M. (2016). *A Neural Algorithm of Artistic Style.* CVPR.  
  [arXiv:1508.06576](https://arxiv.org/abs/1508.06576)
- [PyTorch Neural Style Transfer Tutorial](https://pytorch.org/tutorials/advanced/neural_style_tutorial.html)
