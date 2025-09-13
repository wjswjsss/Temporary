# multivqa/codebooks/kmeans_codebook.py
from typing import Optional
import numpy as np
from sklearn.cluster import MiniBatchKMeans
import joblib
from .base import Codebook

class KMeansCodebook(Codebook):
    def __init__(self, k: int = 512, batch_size: int = 1024, seed: int = 42):
        self.k = k
        self.batch_size = batch_size
        self.km: Optional[MiniBatchKMeans] = None
        self.seed = seed

    def fit(self, X: np.ndarray) -> None:
        assert X.ndim == 2, "X must be [N, D]"
        self.km = MiniBatchKMeans(
            n_clusters=self.k, batch_size=self.batch_size, random_state=self.seed
        )
        self.km.fit(X)

    def encode(self, F: np.ndarray) -> np.ndarray:
        """F: [B, P, D] -> [B, P]"""
        assert self.km is not None, "Call fit() or load() first"
        B, P, D = F.shape
        flat = F.reshape(B * P, D)
        idx = self.km.predict(flat)
        return idx.reshape(B, P)

    def decode(self, indices: np.ndarray) -> np.ndarray:
        """Return centroids for each index: [B, P, D]"""
        assert self.km is not None, "Call fit() or load() first"
        centroids = self.km.cluster_centers_
        flat = centroids[indices.reshape(-1)]
        return flat.reshape(*indices.shape, centroids.shape[-1])

    def save(self, path: str) -> None:
        assert self.km is not None, "Nothing to save"
        joblib.dump({"k": self.k, "km": self.km}, path)

    def load(self, path: str) -> None:
        state = joblib.load(path)
        self.k = state["k"]
        self.km = state["km"]
