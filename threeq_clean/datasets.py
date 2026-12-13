"""Dataset loaders and synthetic task generators for 3Q / PDM experiments."""

from __future__ import annotations

import gzip
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from torch.utils.data import TensorDataset


@dataclass
class DatasetBundle:
    """Container holding train/val/test tensors and metadata."""

    name: str
    task_type: str  # "classification" or "regression"
    x_train: torch.Tensor
    y_train: torch.Tensor
    x_test: torch.Tensor
    y_test: torch.Tensor
    x_val: Optional[torch.Tensor] = None
    y_val: Optional[torch.Tensor] = None
    input_dim: int = 0
    output_dim: int = 0
    num_classes: int = 0
    meta: dict = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        self.input_dim = int(self.x_train.shape[1])
        self.output_dim = int(self.y_train.shape[1])
        if self.meta is None:
            self.meta = {}

    def train_dataset(self) -> TensorDataset:
        return TensorDataset(self.x_train, self.y_train)

    def test_dataset(self) -> TensorDataset:
        return TensorDataset(self.x_test, self.y_test)

    def val_dataset(self) -> Optional[TensorDataset]:
        if self.x_val is None or self.y_val is None:
            return None
        return TensorDataset(self.x_val, self.y_val)


def make_xor_dataset(*, centered: bool = True, one_hot: bool = False) -> DatasetBundle:
    """Build the 4-point XOR benchmark.

    Args:
        centered: If True, inputs are in {-1, +1}^2 (symmetric around origin, no bias needed).
                  If False, inputs are in {0, 1}^2 (matches third_party/PDM/xor/firing_rate_xor.py).
        one_hot:  If True, targets have shape [4, 2]; otherwise scalar [4, 1].
    """
    if centered:
        x_np = np.array(
            [[-1.0, -1.0], [-1.0, 1.0], [1.0, -1.0], [1.0, 1.0]],
            dtype=np.float32,
        )
    else:
        x_np = np.array(
            [[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]],
            dtype=np.float32,
        )
    y_idx = np.array([0, 1, 1, 0], dtype=np.int64)
    if one_hot:
        y_np = np.eye(2, dtype=np.float32)[y_idx]
    else:
        y_np = y_idx.astype(np.float32).reshape(-1, 1)

    x_t = torch.from_numpy(x_np)
    y_t = torch.from_numpy(y_np)
    return DatasetBundle(
        name="xor",
        task_type="classification",
        x_train=x_t,
        y_train=y_t,
        x_test=x_t.clone(),
        y_test=y_t.clone(),
        num_classes=2,
        meta={"centered": centered, "one_hot": one_hot, "y_index": y_idx},
    )


def make_two_moons_datasets(
    *,
    n_samples: int = 400,
    noise: float = 0.12,
    test_size: float = 0.25,
    seed: int = 42,
    one_hot: bool = True,
) -> DatasetBundle:
    """Generate standardized Two-Moons train/test datasets with stratified split."""
    from sklearn.datasets import make_moons
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler

    x_raw, y_idx = make_moons(n_samples=n_samples, noise=noise, random_state=seed)
    x_tr_raw, x_te_raw, y_tr_idx, y_te_idx = train_test_split(
        x_raw,
        y_idx,
        test_size=test_size,
        random_state=seed,
        stratify=y_idx,
    )

    scaler = StandardScaler()
    x_tr = scaler.fit_transform(x_tr_raw).astype(np.float32)
    x_te = scaler.transform(x_te_raw).astype(np.float32)

    if one_hot:
        y_tr = np.eye(2, dtype=np.float32)[y_tr_idx]
        y_te = np.eye(2, dtype=np.float32)[y_te_idx]
    else:
        y_tr = y_tr_idx.astype(np.float32).reshape(-1, 1)
        y_te = y_te_idx.astype(np.float32).reshape(-1, 1)

    return DatasetBundle(
        name="two_moons",
        task_type="classification",
        x_train=torch.from_numpy(x_tr),
        y_train=torch.from_numpy(y_tr),
        x_test=torch.from_numpy(x_te),
        y_test=torch.from_numpy(y_te),
        num_classes=2,
        meta={
            "x_train_raw": x_tr_raw.astype(np.float32),
            "x_test_raw": x_te_raw.astype(np.float32),
            "y_train_index": y_tr_idx.astype(np.int64),
            "y_test_index": y_te_idx.astype(np.int64),
            "x_mean": scaler.mean_.astype(np.float32),
            "x_scale": scaler.scale_.astype(np.float32),
            "noise": noise,
            "seed": seed,
            "one_hot": one_hot,
        },
    )


def _read_idx_file(path: Path) -> np.ndarray:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rb") as f:
        header = f.read(4)
        _, _, dtype_code, ndim = struct.unpack(">BBBB", header)
        if dtype_code != 0x08:
            raise ValueError(f"Unsupported IDX dtype code {dtype_code:#x} in {path}.")
        dims = struct.unpack(">" + "I" * ndim, f.read(4 * ndim))
        data = np.frombuffer(f.read(), dtype=np.uint8)
    return data.reshape(dims).copy()


def _resolve_idx_file(raw_dir: Path, stem: str) -> Optional[Path]:
    for name in (stem, f"{stem}.gz"):
        candidate = raw_dir / name
        if candidate.is_file():
            return candidate
    return None


def _find_local_mnist_raw_dir(data_dir: str | Path | None = None) -> Optional[Path]:
    pkg_dir = Path(__file__).resolve().parent
    repo_root = pkg_dir.parent
    candidates: list[Path] = []
    if data_dir is not None:
        base = Path(data_dir)
        candidates.extend([base, base / "raw", base / "MNIST" / "raw"])
    candidates.extend(
        [
            repo_root / "data" / "MNIST" / "raw",
            repo_root.parent / "data" / "MNIST" / "raw",
            repo_root
            / "third_party"
            / "PDM"
            / "contrastive_pdm"
            / "Simulations"
            / "MNIST"
            / "data"
            / "MNIST"
            / "raw",
        ]
    )
    required = [
        "train-images-idx3-ubyte",
        "train-labels-idx1-ubyte",
        "t10k-images-idx3-ubyte",
        "t10k-labels-idx1-ubyte",
    ]
    for cand in candidates:
        if cand.is_dir() and all(_resolve_idx_file(cand, stem) is not None for stem in required):
            return cand
    return None


def load_mnist_datasets(
    *,
    data_dir: str | Path | None = None,
    n_val: int = 10000,
    val_split_seed: int = 0,
    one_hot: bool = True,
    max_train: int | None = None,
    max_test: int | None = None,
) -> DatasetBundle:
    """Load flattened [0, 1] MNIST tensors with official 50k/10k/10k train/val/test split.

    Prefers reading local raw IDX files directly (zero torchvision dependency) and falls
    back to torchvision.datasets.MNIST(..., download=True) if local files are absent.
    """
    raw_dir = _find_local_mnist_raw_dir(data_dir)
    if raw_dir is not None:
        x_tr_u8 = _read_idx_file(_resolve_idx_file(raw_dir, "train-images-idx3-ubyte"))  # type: ignore[arg-type]
        y_tr_u8 = _read_idx_file(_resolve_idx_file(raw_dir, "train-labels-idx1-ubyte"))  # type: ignore[arg-type]
        x_te_u8 = _read_idx_file(_resolve_idx_file(raw_dir, "t10k-images-idx3-ubyte"))  # type: ignore[arg-type]
        y_te_u8 = _read_idx_file(_resolve_idx_file(raw_dir, "t10k-labels-idx1-ubyte"))  # type: ignore[arg-type]
        x_train_full = torch.from_numpy(x_tr_u8.reshape(-1, 784).astype(np.float32) / 255.0)
        y_train_full_idx = torch.from_numpy(y_tr_u8.astype(np.int64))
        x_test = torch.from_numpy(x_te_u8.reshape(-1, 784).astype(np.float32) / 255.0)
        y_test_idx = torch.from_numpy(y_te_u8.astype(np.int64))
        source_desc = f"local_idx:{raw_dir}"
    else:
        import torchvision

        dl_dir = str(Path(data_dir) if data_dir is not None else Path(__file__).resolve().parent / "data")
        tr_ds = torchvision.datasets.MNIST(dl_dir, train=True, download=True)
        te_ds = torchvision.datasets.MNIST(dl_dir, train=False, download=True)
        x_train_full = tr_ds.data.reshape(-1, 784).float() / 255.0
        y_train_full_idx = tr_ds.targets.long()
        x_test = te_ds.data.reshape(-1, 784).float() / 255.0
        y_test_idx = te_ds.targets.long()
        source_desc = f"torchvision:{dl_dir}"

    # Match official split: random permutation with fixed seed 0 -> (60k - n_val) train, n_val val.
    n_total = x_train_full.shape[0]
    if n_val > 0:
        gen = torch.Generator().manual_seed(val_split_seed)
        perm = torch.randperm(n_total, generator=gen)
        n_train = n_total - n_val
        train_idx = perm[:n_train]
        val_idx = perm[n_train:]
        x_train = x_train_full[train_idx]
        y_train_idx = y_train_full_idx[train_idx]
        x_val = x_train_full[val_idx]
        y_val_idx = y_train_full_idx[val_idx]
    else:
        x_train = x_train_full
        y_train_idx = y_train_full_idx
        x_val = None
        y_val_idx = None

    if max_train is not None and max_train < x_train.shape[0]:
        x_train = x_train[:max_train]
        y_train_idx = y_train_idx[:max_train]
    if max_test is not None and max_test < x_test.shape[0]:
        x_test = x_test[:max_test]
        y_test_idx = y_test_idx[:max_test]
    if x_val is not None and max_test is not None and max_test < x_val.shape[0]:
        x_val = x_val[:max_test]
        y_val_idx = y_val_idx[:max_test]  # type: ignore[index]

    def _encode(idx_tensor: torch.Tensor) -> torch.Tensor:
        if one_hot:
            return torch.nn.functional.one_hot(idx_tensor, num_classes=10).float()
        return idx_tensor.float().unsqueeze(1)

    return DatasetBundle(
        name="mnist",
        task_type="classification",
        x_train=x_train,
        y_train=_encode(y_train_idx),
        x_val=x_val,
        y_val=_encode(y_val_idx) if y_val_idx is not None else None,
        x_test=x_test,
        y_test=_encode(y_test_idx),
        num_classes=10,
        meta={
            "source": source_desc,
            "n_train": int(x_train.shape[0]),
            "n_val": int(x_val.shape[0]) if x_val is not None else 0,
            "n_test": int(x_test.shape[0]),
            "val_split_seed": val_split_seed,
        },
    )
