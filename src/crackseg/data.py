"""CrackSeg9k loading, split files, augmentation and a synthetic crack generator.

Split files are plain text, one "image_path<TAB>mask_path<TAB>source" per line, so every
model (ours, baselines, external repos) is trained and scored on exactly the same images.
"""
from __future__ import annotations

import math
import random
import re
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

DEFAULT_SOURCE_MAP = {
    r"^CRACK500": "CRACK500",
    r"^GAPS384": "GAPS384",
    r"^cracktree": "CrackTree200",
    r"^DeepCrack": "DeepCrack",
    r"^Rissbilder": "Rissbilder",
    r"^Volker": "Volker",
    r"^CFD": "CFD",
    r"^Ceramic": "Ceramic",
    r"^noncrack": "noncrack",
    r"^[a-h]_": "Masonry",
}


# --------------------------------------------------------------------------- indexing
def infer_source(stem: str, source_map: dict[str, str] | None = None) -> str:
    """Map a filename stem to its source sub-dataset.

    `source_map` is {regex: name}, checked in order. Without it, `DEFAULT_SOURCE_MAP`
    normalises CrackSeg9k prefixes (`CRACK500`, `GAPS384`, `CrackTree200`, `Masonry`),
    falling back to the leading alphabetic token of the stem.
    """
    smap = source_map if source_map is not None else DEFAULT_SOURCE_MAP
    for pattern, name in smap.items():
        if re.search(pattern, stem, flags=re.IGNORECASE):
            return name
    if source_map is not None:
        return "unknown"
    m = re.match(r"([A-Za-z]+)", stem)
    return m.group(1) if m else "unknown"


def index_pairs(image_dir: Path, mask_dir: Path, source_map=None) -> list[tuple[str, str, str]]:
    masks = {p.stem: p for p in mask_dir.rglob("*") if p.suffix.lower() in IMG_EXTS}
    pairs = []
    for img in sorted(p for p in image_dir.rglob("*") if p.suffix.lower() in IMG_EXTS):
        mask = masks.get(img.stem)
        if mask is not None:
            pairs.append((str(img), str(mask), infer_source(img.stem, source_map)))
    return pairs


def stratified_split(pairs, ratios=(0.9, 0.05, 0.05), seed=0, holdout: str | None = None):
    """Split per source so every sub-dataset keeps the same train/val/test proportion.

    With `holdout`, that source goes entirely to test (leave-one-source-out) and is
    removed from train/val.
    """
    rng = random.Random(seed)
    by_src: dict[str, list] = {}
    for p in pairs:
        by_src.setdefault(p[2], []).append(p)
    train, val, test = [], [], []
    for src, items in sorted(by_src.items()):
        items = sorted(items)
        rng.shuffle(items)
        if holdout and src == holdout:
            test += items
            continue
        n_val = max(1, round(len(items) * ratios[1]))
        n_test = 0 if holdout else max(1, round(len(items) * ratios[2]))
        test += items[:n_test]
        val += items[n_test:n_test + n_val]
        train += items[n_test + n_val:]
    return train, val, test


def write_split(path: Path, items):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(f"{i}\t{m}\t{s}\n" for i, m, s in items))


def read_split(path: str | Path):
    rows = []
    for line in Path(path).read_text().splitlines():
        if not line:
            continue
        img_p, mask_p, src = line.split("\t")
        rows.append((img_p.replace("\\", "/"), mask_p.replace("\\", "/"), src))
    return rows


# --------------------------------------------------------------------------- io
def read_image(path: str) -> np.ndarray:
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def read_mask(path: str) -> np.ndarray:
    m = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if m is None:
        raise FileNotFoundError(path)
    return (m > 127).astype(np.uint8)


# --------------------------------------------------------------------------- augmentation
class TrainAug:
    """Geometric + photometric augmentation. Nearest-neighbour for masks so thin cracks stay binary."""

    def __init__(self, crop: int, scale=(0.75, 1.5), color=0.2):
        self.crop, self.scale, self.color = crop, scale, color

    def __call__(self, img, mask):
        s = random.uniform(*self.scale)
        h, w = mask.shape
        nh, nw = max(self.crop, int(h * s)), max(self.crop, int(w * s))
        img = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
        mask = cv2.resize(mask, (nw, nh), interpolation=cv2.INTER_NEAREST)
        y, x = random.randint(0, nh - self.crop), random.randint(0, nw - self.crop)
        img, mask = img[y:y + self.crop, x:x + self.crop], mask[y:y + self.crop, x:x + self.crop]
        if random.random() < 0.5:
            img, mask = img[:, ::-1], mask[:, ::-1]
        if random.random() < 0.5:
            img, mask = img[::-1], mask[::-1]
        k = random.randint(0, 3)
        img, mask = np.rot90(img, k), np.rot90(mask, k)
        img = img.astype(np.float32)
        if self.color:
            a = 1 + random.uniform(-self.color, self.color)
            b = 255 * random.uniform(-self.color, self.color) / 2
            img = np.clip(img * a + b, 0, 255)
        return np.ascontiguousarray(img), np.ascontiguousarray(mask)


def to_tensor(img: np.ndarray, mask: np.ndarray):
    img = (img.astype(np.float32) / 255.0 - MEAN) / STD
    return torch.from_numpy(img.transpose(2, 0, 1).copy()), torch.from_numpy(mask.astype(np.float32))[None]


def corrupt(img: np.ndarray, kind: str, level: float, seed: int = 0) -> np.ndarray:
    """Test-time corruptions for the robustness study (E7). `img` is uint8 RGB."""
    rng = np.random.default_rng(seed)
    f = img.astype(np.float32)
    if kind == "noise":
        f = f + rng.normal(0, level * 255, f.shape)
    elif kind == "blur":
        f = cv2.GaussianBlur(f, (0, 0), level)
    elif kind == "motion":
        k = np.zeros((int(level), int(level)), np.float32)
        k[int(level) // 2] = 1.0 / int(level)
        f = cv2.filter2D(f, -1, k)
    elif kind == "jpeg":
        ok, enc = cv2.imencode(".jpg", img[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, int(level)])
        f = cv2.imdecode(enc, cv2.IMREAD_COLOR)[..., ::-1].astype(np.uint8).astype(np.float32)
    elif kind == "bright":
        f = f * level
    else:
        raise ValueError(kind)
    return np.clip(f, 0, 255).astype(np.uint8)


class CrackDataset(Dataset):
    def __init__(self, items, aug=None, size: int | None = None, corruption: tuple[str, float] | None = None):
        self.items, self.aug, self.size, self.corruption = items, aug, size, corruption

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        img_p, mask_p, src = self.items[i]
        img, mask = read_image(img_p), read_mask(mask_p)
        if mask.shape != img.shape[:2]:
            mask = cv2.resize(mask, img.shape[1::-1], interpolation=cv2.INTER_NEAREST)
        if self.size and not self.aug:
            img = cv2.resize(img, (self.size, self.size), interpolation=cv2.INTER_LINEAR)
            mask = cv2.resize(mask, (self.size, self.size), interpolation=cv2.INTER_NEAREST)
        if self.corruption:
            img = corrupt(img, *self.corruption, seed=i)
        if self.aug:
            img, mask = self.aug(img, mask)
        x, y = to_tensor(img, mask)
        return x, y, {"name": Path(img_p).stem, "source": src}


# --------------------------------------------------------------------------- synthetic
def synth_crack(size=256, seed=None, max_width=4):
    """Random-walk polyline cracks on textured background. For smoke tests only."""
    rng = np.random.default_rng(seed)
    base = rng.normal(150, 12, (size, size)).astype(np.float32)
    base = cv2.GaussianBlur(base, (0, 0), 3) + rng.normal(0, 6, (size, size))
    mask = np.zeros((size, size), np.uint8)
    for _ in range(rng.integers(1, 4)):
        x, y = rng.uniform(0, size, 2)
        ang = rng.uniform(0, 2 * math.pi)
        pts = []
        for _ in range(rng.integers(20, 60)):
            ang += rng.normal(0, 0.25)
            x, y = x + 6 * math.cos(ang), y + 6 * math.sin(ang)
            pts.append((int(x), int(y)))
        cv2.polylines(mask, [np.array(pts, np.int32)], False, 1, int(rng.integers(1, max_width + 1)))
    img = np.where(mask > 0, base * 0.45, base)
    img = np.clip(np.repeat(img[..., None], 3, axis=2), 0, 255).astype(np.uint8)
    return img, mask


def make_synthetic_dataset(root: Path, n=64, size=256, seed=0):
    """Write a tiny CrackSeg9k-shaped folder (images/, masks/) with two fake sources."""
    (root / "images").mkdir(parents=True, exist_ok=True)
    (root / "masks").mkdir(parents=True, exist_ok=True)
    for i in range(n):
        img, mask = synth_crack(size, seed=seed + i)
        name = f"{'SynA' if i % 2 else 'SynB'}_{i:04d}"
        cv2.imwrite(str(root / "images" / f"{name}.jpg"), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
        cv2.imwrite(str(root / "masks" / f"{name}.png"), mask * 255)
    return root
