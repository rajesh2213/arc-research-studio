"""Synthetic in-repo datasets for the AI/ML lab ().

No network downloads. Splits are deterministic from a seed.
"""

from __future__ import annotations

from typing import Any

import numpy as np

DATASET_CATALOG = (
    {
        "dataset_id": "synthetic_blobs_2d",
        "task": "binary_classification",
        "n_features": 2,
        "description": "Two Gaussian blobs in 2D (synthetic, in-repo).",
        "default_n": 64,
    },
    {
        "dataset_id": "synthetic_xor",
        "task": "binary_classification",
        "n_features": 2,
        "description": "XOR-like labels on a 2D grid (synthetic, in-repo).",
        "default_n": 64,
    },
    {
        "dataset_id": "synthetic_in_repo",
        "task": "binary_classification",
        "n_features": 2,
        "description": "Alias of synthetic_blobs_2d for FU-05 compatibility.",
        "default_n": 64,
        "alias_of": "synthetic_blobs_2d",
    },
)


def list_datasets() -> list[dict[str, Any]]:
    return [dict(item) for item in DATASET_CATALOG]


def resolve_dataset_id(dataset_id: str) -> str:
    for item in DATASET_CATALOG:
        if item["dataset_id"] == dataset_id:
            return str(item.get("alias_of") or item["dataset_id"])
    raise KeyError(f"unknown dataset_id={dataset_id!r}")


def load_split(
    dataset_id: str,
    *,
    split: str = "train",
    n: int = 64,
    seed: int = 0,
    train_fraction: float = 0.75,
) -> dict[str, Any]:
    """Return X, y for train or test split. Caps n at 256."""
    resolved = resolve_dataset_id(dataset_id)
    n = max(8, min(int(n), 256))
    train_fraction = min(0.9, max(0.5, float(train_fraction)))
    rng = np.random.default_rng(int(seed))
    if resolved == "synthetic_blobs_2d":
        centers = np.array([[-1.0, -1.0], [1.0, 1.0]])
        labels = rng.integers(0, 2, size=n)
        X = centers[labels] + rng.normal(0.0, 0.45, size=(n, 2))
        y = labels.astype(int)
    elif resolved == "synthetic_xor":
        X = rng.uniform(-1.0, 1.0, size=(n, 2))
        y = ((X[:, 0] > 0) ^ (X[:, 1] > 0)).astype(int)
    else:
        raise KeyError(f"unsupported resolved dataset={resolved!r}")

    idx = rng.permutation(n)
    cut = max(1, min(n - 1, int(round(n * train_fraction))))
    train_idx, test_idx = idx[:cut], idx[cut:]
    chosen = train_idx if split == "train" else test_idx
    return {
        "dataset_id": dataset_id,
        "resolved_id": resolved,
        "split": split,
        "seed": int(seed),
        "n_total": n,
        "n_split": int(len(chosen)),
        "X": X[chosen],
        "y": y[chosen],
        "downloaded": False,
        "source": "synthetic_in_repo",
    }
