"""The HemoAtlas backbone: a cell crop in, a 384-number portrait of the cell out.

The backbone is DinoBloom-S (Koch et al., "DinoBloom: A Foundation Model for
Generalizable Cell Embeddings in Hematology", MICCAI 2024; Apache 2.0, see
models/hemoatlas/backbone/LICENSE and NOTICE.md): a DINOv2 ViT-S/14 its authors
trained self-supervised on single blood cells from 13 public datasets. HemoAtlas
uses the published weights unchanged; what HemoScan adds is everything around
them — the reference atlas, the unknown-object threshold, the tests and the
product path (hemoscan.atlas.bank, hemoscan.atlas.service).

The network is written out here (about 80 lines of PyTorch) instead of pulling
the DINOv2 repository through ``torch.hub``: no code is downloaded at run time,
and the published checkpoint loads into it with ``strict=True``, so every
weight has a home and nothing is silently left at its initial value.

Weights: Hugging Face ``MarrLab/DinoBloom`` at revision ``e025b68``,
``pytorch_model_s.bin``. Its SHA-256 is checked before loading
(``EXPECTED_SHA256``), and it is read with ``weights_only=True``.

Input as in the authors' code: RGB resized to 224 x 224, scaled to 0-1 and
normalised with the ImageNet mean and std. Output: the class token after the
final layer norm, scaled to unit length.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.nn import functional as F

EXPECTED_SHA256 = "76d40c40ef74867e507783f3d5d341b5d0d65a7efc40b03d526795f07882367d"
IMAGE_SIZE = 224
PATCH = 14
DIM = 384
DEPTH = 12
HEADS = 6
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


class Attention(nn.Module):
    def __init__(self, dim: int, heads: int) -> None:
        super().__init__()
        self.heads = heads
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, n, c = x.shape
        q, k, v = self.qkv(x).reshape(b, n, 3, self.heads, c // self.heads).permute(2, 0, 3, 1, 4)
        x = F.scaled_dot_product_attention(q, k, v)
        return self.proj(x.transpose(1, 2).reshape(b, n, c))


class Mlp(nn.Module):
    def __init__(self, dim: int, hidden: int) -> None:
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden)
        self.fc2 = nn.Linear(hidden, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.gelu(self.fc1(x)))


class LayerScale(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.gamma = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.gamma


class Block(nn.Module):
    def __init__(self, dim: int, heads: int) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, eps=1e-6)
        self.attn = Attention(dim, heads)
        self.ls1 = LayerScale(dim)
        self.norm2 = nn.LayerNorm(dim, eps=1e-6)
        self.mlp = Mlp(dim, dim * 4)
        self.ls2 = LayerScale(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.ls1(self.attn(self.norm1(x)))
        return x + self.ls2(self.mlp(self.norm2(x)))


class PatchEmbed(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.proj = nn.Conv2d(3, dim, kernel_size=PATCH, stride=PATCH)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x).flatten(2).transpose(1, 2)


class DinoV2Small(nn.Module):
    """DINOv2 ViT-S/14 without registers, fixed at 224 px (257 tokens)."""

    def __init__(self) -> None:
        super().__init__()
        tokens = 1 + (IMAGE_SIZE // PATCH) ** 2
        self.cls_token = nn.Parameter(torch.zeros(1, 1, DIM))
        self.pos_embed = nn.Parameter(torch.zeros(1, tokens, DIM))
        self.mask_token = nn.Parameter(torch.zeros(1, DIM))   # used only in DINOv2 training
        self.patch_embed = PatchEmbed(DIM)
        self.blocks = nn.ModuleList(Block(DIM, HEADS) for _ in range(DEPTH))
        self.norm = nn.LayerNorm(DIM, eps=1e-6)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[-2:] != (IMAGE_SIZE, IMAGE_SIZE):
            raise ValueError(f"the HemoAtlas backbone takes {IMAGE_SIZE} px input, got {tuple(x.shape[-2:])}")
        x = self.patch_embed(x)
        x = torch.cat([self.cls_token.expand(x.shape[0], -1, -1), x], dim=1) + self.pos_embed
        for block in self.blocks:
            x = block(x)
        return self.norm(x)[:, 0]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_backbone(path: Path, expected_sha256: str = EXPECTED_SHA256) -> DinoV2Small:
    actual = sha256_file(path)
    if actual != expected_sha256:
        raise RuntimeError(f"HemoAtlas backbone weights {path} have SHA-256 {actual}, expected {expected_sha256}")
    model = DinoV2Small()
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True), strict=True)
    return model.eval()


def preprocess(crops_rgb: list[np.ndarray]) -> torch.Tensor:
    """RGB uint8 crops of any size -> normalised (N, 3, 224, 224) tensor."""
    batch = np.empty((len(crops_rgb), IMAGE_SIZE, IMAGE_SIZE, 3), dtype=np.float32)
    for i, crop in enumerate(crops_rgb):
        image = Image.fromarray(np.ascontiguousarray(crop)).convert("RGB")
        if image.size != (IMAGE_SIZE, IMAGE_SIZE):
            image = image.resize((IMAGE_SIZE, IMAGE_SIZE), Image.BILINEAR)
        batch[i] = (np.asarray(image, dtype=np.float32) / 255.0 - MEAN) / STD
    return torch.from_numpy(batch).permute(0, 3, 1, 2).contiguous()


@torch.inference_mode()
def embed(model: DinoV2Small, crops_rgb: list[np.ndarray], batch_size: int = 32) -> np.ndarray:
    """Unit-length float32 features, one row per crop."""
    rows = []
    for start in range(0, len(crops_rgb), batch_size):
        features = model(preprocess(crops_rgb[start:start + batch_size]))
        rows.append(F.normalize(features, dim=1).numpy())
    return np.concatenate(rows) if rows else np.zeros((0, DIM), dtype=np.float32)
