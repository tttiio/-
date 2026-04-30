from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image


@dataclass(frozen=True)
class SampleRecord:
    path: Path
    label: int


class EuroSATDataModule:
    def __init__(
        self,
        root: str | Path,
        train_ratio: float = 0.7,
        val_ratio: float = 0.15,
        seed: int = 42,
        cache_images: bool = True,
        subset_per_class: Optional[int] = None,
    ) -> None:
        if train_ratio <= 0 or val_ratio <= 0 or train_ratio + val_ratio >= 1:
            raise ValueError("train_ratio and val_ratio must be positive and sum to less than 1.")
        self.root = Path(root)
        self.train_ratio = train_ratio
        self.val_ratio = val_ratio
        self.seed = seed
        self.cache_images = cache_images
        self.subset_per_class = subset_per_class

        self.class_names: List[str] = []
        self.samples: List[SampleRecord] = []
        self.images: Optional[np.ndarray] = None
        self.image_shape: Optional[Tuple[int, int, int]] = None
        self.num_features: Optional[int] = None
        self.mean: Optional[np.ndarray] = None
        self.std: Optional[np.ndarray] = None
        self.splits: Dict[str, np.ndarray] = {}

    @property
    def num_classes(self) -> int:
        return len(self.class_names)

    def prepare(self) -> None:
        if not self.root.exists():
            raise FileNotFoundError(f"Dataset root does not exist: {self.root}")
        self._scan_samples()
        self._build_splits()
        if self.cache_images:
            self._cache_all_images()
        self._compute_normalization()

    def _scan_samples(self) -> None:
        class_dirs = sorted([path for path in self.root.iterdir() if path.is_dir() and not path.name.startswith(".")], key=lambda item: item.name)
        if not class_dirs:
            raise ValueError(f"No class folders found in {self.root}")

        rng = np.random.default_rng(self.seed)
        self.class_names = [path.name for path in class_dirs]
        self.samples = []

        for label, class_dir in enumerate(class_dirs):
            class_files = sorted(class_dir.glob("*.jpg"))
            if self.subset_per_class is not None and self.subset_per_class < len(class_files):
                perm = rng.permutation(len(class_files))[: self.subset_per_class]
                class_files = [class_files[index] for index in sorted(perm.tolist())]
            if not class_files:
                raise ValueError(f"No jpg files found in {class_dir}")
            self.samples.extend(SampleRecord(path=file_path, label=label) for file_path in class_files)

        first_image = self._read_image(self.samples[0].path)
        self.image_shape = first_image.shape
        self.num_features = int(np.prod(self.image_shape))

    def _build_splits(self) -> None:
        indices_by_label: Dict[int, List[int]] = {label: [] for label in range(self.num_classes)}
        for index, sample in enumerate(self.samples):
            indices_by_label[sample.label].append(index)

        rng = np.random.default_rng(self.seed)
        train_indices: List[int] = []
        val_indices: List[int] = []
        test_indices: List[int] = []

        for label in range(self.num_classes):
            class_indices = np.array(indices_by_label[label], dtype=np.int64)
            rng.shuffle(class_indices)
            count = len(class_indices)
            train_end = int(count * self.train_ratio)
            val_end = train_end + int(count * self.val_ratio)
            if train_end <= 0 or val_end <= train_end or val_end >= count:
                raise ValueError("Split ratios create an empty train/val/test split.")
            train_indices.extend(class_indices[:train_end].tolist())
            val_indices.extend(class_indices[train_end:val_end].tolist())
            test_indices.extend(class_indices[val_end:].tolist())

        self.splits = {
            "train": np.array(train_indices, dtype=np.int64),
            "val": np.array(val_indices, dtype=np.int64),
            "test": np.array(test_indices, dtype=np.int64),
        }

    def _cache_all_images(self) -> None:
        if self.image_shape is None or self.num_features is None:
            raise RuntimeError("Dataset metadata is not initialized.")
        self.images = np.empty((len(self.samples), self.num_features), dtype=np.uint8)
        for index, sample in enumerate(self.samples):
            self.images[index] = self._read_image(sample.path).reshape(-1)

    def _read_image(self, path: Path) -> np.ndarray:
        with Image.open(path) as image:
            rgb_image = image.convert("RGB")
            array = np.asarray(rgb_image, dtype=np.uint8)
        if array.ndim != 3:
            raise ValueError(f"Expected RGB image, got shape {array.shape} from {path}")
        return array

    def _load_uint8_batch(self, batch_indices: Sequence[int]) -> np.ndarray:
        if self.num_features is None:
            raise RuntimeError("Dataset metadata is not initialized.")
        if self.images is not None:
            return self.images[np.asarray(batch_indices, dtype=np.int64)]
        batch = np.empty((len(batch_indices), self.num_features), dtype=np.uint8)
        for row, sample_index in enumerate(batch_indices):
            batch[row] = self._read_image(self.samples[int(sample_index)].path).reshape(-1)
        return batch

    def _compute_normalization(self, stats_batch_size: int = 256) -> None:
        if self.num_features is None:
            raise RuntimeError("Dataset metadata is not initialized.")
        train_indices = self.splits["train"]
        running_sum = np.zeros(self.num_features, dtype=np.float64)
        running_sumsq = np.zeros(self.num_features, dtype=np.float64)
        total_count = 0

        for start in range(0, len(train_indices), stats_batch_size):
            batch_indices = train_indices[start : start + stats_batch_size]
            batch = self._load_uint8_batch(batch_indices).astype(np.float64) / 255.0
            running_sum += batch.sum(axis=0)
            running_sumsq += np.square(batch).sum(axis=0)
            total_count += batch.shape[0]

        mean = running_sum / total_count
        variance = running_sumsq / total_count - np.square(mean)
        std = np.sqrt(np.maximum(variance, 1e-6))
        self.mean = mean.astype(np.float32)
        self.std = std.astype(np.float32)

    def iter_split(
        self,
        split: str,
        batch_size: int,
        shuffle: bool,
        seed: Optional[int] = None,
    ) -> Iterator[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
        if self.mean is None or self.std is None:
            raise RuntimeError("Normalization statistics are not initialized.")
        indices = self.splits[split].copy()
        if shuffle:
            rng = np.random.default_rng(self.seed if seed is None else seed)
            rng.shuffle(indices)
        for start in range(0, len(indices), batch_size):
            batch_indices = indices[start : start + batch_size]
            batch_uint8 = self._load_uint8_batch(batch_indices)
            batch = batch_uint8.astype(np.float32) / 255.0
            batch = (batch - self.mean) / self.std
            labels = np.array([self.samples[index].label for index in batch_indices], dtype=np.int64)
            yield batch, labels, batch_indices

    def get_split_size(self, split: str) -> int:
        return int(len(self.splits[split]))

    def get_sample_path(self, index: int) -> str:
        return str(self.samples[index].path)

    def get_raw_image(self, index: int) -> np.ndarray:
        image = self._load_uint8_batch([index])[0]
        if self.image_shape is None:
            raise RuntimeError("Dataset metadata is not initialized.")
        return image.reshape(self.image_shape)

    def summary(self) -> Dict[str, object]:
        if self.image_shape is None:
            raise RuntimeError("Dataset metadata is not initialized.")
        return {
            "root": str(self.root),
            "num_classes": self.num_classes,
            "class_names": self.class_names,
            "image_shape": list(self.image_shape),
            "num_features": self.num_features,
            "split_sizes": {name: int(len(indices)) for name, indices in self.splits.items()},
            "cache_images": self.cache_images,
            "subset_per_class": self.subset_per_class,
        }
