# multivqa/features/encoders/base.py
from abc import ABC, abstractmethod
from typing import Tuple
import torch

class VisionEncoder(ABC):
    @abstractmethod
    def encode(self, images: torch.Tensor) -> Tuple[torch.Tensor, Tuple[int, int]]:
        """
        Args
          images: float tensor in [0,1], shape [B, 3, H, W]
        Returns
          feats: [B, P, D] patch tokens (no CLS token)
          grid_hw: (H_patches, W_patches)
        """
        ...
