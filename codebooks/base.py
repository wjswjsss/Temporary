# multivqa/codebooks/base.py
from abc import ABC, abstractmethod
from typing import Any
import numpy as np

class Codebook(ABC):
    @abstractmethod
    def fit(self, X: np.ndarray) -> None:
        """X: [N, D] pooled patch features to learn centroids."""
        ...

    @abstractmethod
    def encode(self, F: np.ndarray) -> np.ndarray:
        """F: [B, P, D] -> indices [B, P] (nearest centroid per patch)."""
        ...

    @abstractmethod
    def decode(self, indices: np.ndarray) -> np.ndarray:
        """Optional: map indices back to centroids [B, P, D]."""
        ...

    @abstractmethod
    def save(self, path: str) -> None:
        ...

    @abstractmethod
    def load(self, path: str) -> None:
        ...
