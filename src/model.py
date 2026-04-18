"""
model.py
--------
Defines the VGG19-based feature extractor for Neural Style Transfer.

The key idea:
  - Content loss  : MSE between feature maps of the *target* and *content* image
                    at a single deep layer (conv4_2).
  - Style loss    : MSE between Gram matrices of the *target* and *style* image
                    at multiple shallow layers.
  - Gram matrix   : G = F * F^T  (captures texture / style correlations)
  - Total loss    : alpha * content_loss + beta * style_loss
"""

import torch
import torch.nn as nn
import torchvision.models as models


# ─────────────────────────────────────────────────────────────────────────────
# 1.  VGG-19 layer mapping
#     We use *ReLU* outputs, not raw Conv outputs — ReLU activations are sparser
#     and more perceptually meaningful (standard in rrmina, PyTorch tutorial).
#
#     VGG-19 feature indices (vgg19.features):
#       0  Conv1_1   1  ReLU1_1   2  Conv1_2   3  ReLU1_2   4  Pool1
#       5  Conv2_1   6  ReLU2_1   7  Conv2_2   8  ReLU2_2   9  Pool2
#      10  Conv3_1  11  ReLU3_1  ...                        18  Pool3
#      19  Conv4_1  20  ReLU4_1  21  Conv4_2  22  ReLU4_2  ...  27  Pool4
#      28  Conv5_1  29  ReLU5_1  ...                        36  Pool5
#
#     Content layer  : 'relu4_2'  →  index 22
#     Style  layers  : 'relu1_1', 'relu2_1', 'relu3_1', 'relu4_1', 'relu5_1'
#                      →  indices  1,  6, 11, 20, 29
# ─────────────────────────────────────────────────────────────────────────────

CONTENT_LAYER = "22"   # relu4_2 – captures high-level content structure
STYLE_LAYERS  = {      # captures multi-scale texture / style information
    "1" : 1.0,   # relu1_1
    "6" : 1.0,   # relu2_1
    "11": 1.0,   # relu3_1
    "20": 1.0,   # relu4_1
    "29": 1.0,   # relu5_1
}


# ─────────────────────────────────────────────────────────────────────────────
# 2.  Gram Matrix – encodes style as feature correlations
# ─────────────────────────────────────────────────────────────────────────────

def gram_matrix(feature_map: torch.Tensor) -> torch.Tensor:
    """
    Compute the Gram matrix for a single feature map.

    Args:
        feature_map : Tensor of shape (1, C, H, W)

    Returns:
        gram        : Tensor of shape (C, C)
                      G_ij = sum_{k} F_ik * F_jk  / (C * H * W)
                      Normalised to keep values comparable across layer sizes.
    """
    # Remove batch dimension → (C, H, W)
    _, C, H, W = feature_map.size()
    # Reshape to (C, H*W) so each row = one filter's activations flattened
    features = feature_map.view(C, H * W)
    # Gram = F * F^T  → (C, C)   captures co-occurrence of every filter pair
    gram = torch.mm(features, features.t())
    # Normalise by total number of elements to avoid scale exploding with image size
    return gram / (C * H * W)


# ─────────────────────────────────────────────────────────────────────────────
# 3.  Content Loss Module
# ─────────────────────────────────────────────────────────────────────────────

class ContentLoss(nn.Module):
    """
    Computes MSE loss between the target feature map and a fixed content
    feature map (captured once at the start of training).

    The target features are *detached* so that gradients only flow through
    the target image, not back into the content reference.
    """

    def __init__(self, target_features: torch.Tensor) -> None:
        super().__init__()
        # Store a frozen copy of the content feature map
        self.target = target_features.detach()
        self.loss   = torch.tensor(0.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self.loss = nn.functional.mse_loss(x, self.target)
        return x   # pass-through so the tensor keeps flowing through VGG


# ─────────────────────────────────────────────────────────────────────────────
# 4.  Style Loss Module
# ─────────────────────────────────────────────────────────────────────────────

class StyleLoss(nn.Module):
    """
    Computes MSE loss between the Gram matrix of the target feature map and a
    fixed Gram matrix of the style image (captured once at the start).
    """

    def __init__(self, target_features: torch.Tensor) -> None:
        super().__init__()
        # Pre-compute and freeze the style Gram matrix
        self.target_gram = gram_matrix(target_features).detach()
        self.loss        = torch.tensor(0.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        current_gram = gram_matrix(x)
        self.loss    = nn.functional.mse_loss(current_gram, self.target_gram)
        return x


# ─────────────────────────────────────────────────────────────────────────────
# 5.  VGG19 Feature Extractor
# ─────────────────────────────────────────────────────────────────────────────

class VGG19StyleTransfer(nn.Module):
    """
    Wraps the pretrained VGG-19 feature extractor and inserts
    ContentLoss / StyleLoss modules at the desired layers.

    After calling `set_targets(content_img, style_img)`, you can run the
    optimisation loop by:
        1. Passing the *target* (trainable) image through `self.forward()`
        2. Reading `self.content_loss` and `self.style_loss` for the current loss
    """

    def __init__(self, device: torch.device) -> None:
        super().__init__()
        self.device = device

        # Load pretrained VGG-19 and freeze ALL weights – we never train VGG
        vgg = models.vgg19(weights=models.VGG19_Weights.IMAGENET1K_V1)
        vgg.eval()
        for param in vgg.parameters():
            param.requires_grad_(False)

        # We only need the convolutional feature extractor (not the classifier)
        self._vgg_features: nn.Sequential = vgg.features.to(device)

        # These will be populated by set_targets()
        self._content_loss_modules: list[ContentLoss] = []
        self._style_loss_modules  : list[StyleLoss]   = []

        # Build the model with loss modules inserted inline
        self.model = self._build_model()

    # ── private helpers ──────────────────────────────────────────────────

    def _build_model(self) -> nn.Sequential:
        """
        Walk through VGG-19 layers up to the deepest needed layer and insert
        placeholder ContentLoss / StyleLoss modules *after* relevant layers.

        Note: The actual targets are set later via set_targets().
              We build the structure first with zero-filled placeholders.
        """
        # Temporary dummy input to capture feature shapes (needed for placeholder init)
        dummy = torch.zeros(1, 3, 256, 256, device=self.device)

        layers = nn.Sequential()
        i_conv = 0   # running index over conv layers (for naming)

        deepest_needed = max(
            int(CONTENT_LAYER),
            max(int(k) for k in STYLE_LAYERS)
        )

        for idx, layer in enumerate(self._vgg_features):
            if idx > deepest_needed:
                break   # no need to go deeper

            if isinstance(layer, nn.Conv2d):
                i_conv += 1
                name = f"conv_{i_conv}"
            elif isinstance(layer, nn.ReLU):
                name = f"relu_{i_conv}"
                # Use in-place=False to avoid modifying tensors that loss modules hold
                layer = nn.ReLU(inplace=False)
            elif isinstance(layer, nn.MaxPool2d):
                name = f"pool_{i_conv}"
            elif isinstance(layer, nn.BatchNorm2d):
                name = f"bn_{i_conv}"
            else:
                name = f"layer_{idx}"

            layers.add_module(name, layer)
            dummy = layer(dummy)   # track feature map shape

            layer_idx_str = str(idx)

            # Insert ContentLoss after the content layer
            if layer_idx_str == CONTENT_LAYER:
                cl = ContentLoss(dummy)
                layers.add_module(f"content_loss_{i_conv}", cl)
                self._content_loss_modules.append(cl)

            # Insert StyleLoss after each style layer
            if layer_idx_str in STYLE_LAYERS:
                sl = StyleLoss(dummy)
                layers.add_module(f"style_loss_{i_conv}", sl)
                self._style_loss_modules.append(sl)

        return layers.to(self.device)

    # ── public API ───────────────────────────────────────────────────────

    def set_targets(
        self,
        content_img: torch.Tensor,
        style_img  : torch.Tensor,
    ) -> None:
        """
        Run the content and style images through the model ONCE to capture
        their feature maps / Gram matrices as fixed targets.

        Must be called before starting optimisation.
        """
        # We need to temporarily put the model in evaluation mode so that
        # loss modules don't affect computation
        self.eval()
        with torch.no_grad():
            # Forward content image – ContentLoss modules will capture targets
            self.forward(content_img)
            for cl in self._content_loss_modules:
                cl.target = cl.target   # already set in ContentLoss.__init__

            # Re-set content targets from this forward pass
            # (the placeholder was zero; now we override with real content features)
            content_features = {}
            x = content_img.clone()
            for name, layer in self.model.named_children():
                x = layer(x)
                if "content_loss" in name:
                    # The layer just ran, so its .target was set in __init__ (or overridden below)
                    pass

            # Cleaner approach: run separately to capture actual targets
            self._capture_content_target(content_img)
            self._capture_style_targets(style_img)

    def _capture_content_target(self, content_img: torch.Tensor) -> None:
        """Pass content image through VGG up to content layer and store features."""
        x = content_img.clone()
        deepest_content = int(CONTENT_LAYER)
        for idx, layer in enumerate(self._vgg_features):
            x = layer(x)
            if idx == deepest_content:
                # Update every ContentLoss module with the real target
                for cl in self._content_loss_modules:
                    cl.target = x.detach()
                break

    def _capture_style_targets(self, style_img: torch.Tensor) -> None:
        """Pass style image through VGG up to each style layer and store Gram matrices."""
        x = style_img.clone()
        style_indices = sorted(int(k) for k in STYLE_LAYERS)
        sl_iter = iter(self._style_loss_modules)
        deepest_style = max(style_indices)

        for idx, layer in enumerate(self._vgg_features):
            x = layer(x)
            if idx in style_indices:
                sl = next(sl_iter)
                sl.target_gram = gram_matrix(x).detach()
            if idx >= deepest_style:
                break

    def forward(self, target_img: torch.Tensor) -> torch.Tensor:
        """
        Pass the target (trainable) image through the model.
        Content and style Loss values are accumulated in the loss modules.
        """
        return self.model(target_img)

    # ── loss aggregation ─────────────────────────────────────────────────

    @property
    def content_loss(self) -> torch.Tensor:
        """Sum of all content losses (typically just one layer)."""
        return sum(cl.loss for cl in self._content_loss_modules)

    @property
    def style_loss(self) -> torch.Tensor:
        """Weighted sum of all style losses across layers."""
        return sum(
            STYLE_LAYERS[k] * sl.loss
            for k, sl in zip(STYLE_LAYERS.keys(), self._style_loss_modules)
        )

    def total_loss(
        self,
        content_weight: float = 1.0,
        style_weight  : float = 1e6,
    ) -> torch.Tensor:
        """
        Compute total loss = alpha * content_loss + beta * style_loss.

        Default weights follow the Gatys et al. paper convention where style
        is weighted much more heavily than content.
        """
        return content_weight * self.content_loss + style_weight * self.style_loss
