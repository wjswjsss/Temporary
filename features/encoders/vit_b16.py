# multivqa/features/encoders/vit_b16.py
import math
from typing import Tuple, Optional

import torch
import torch.nn.functional as F

from .base import VisionEncoder

# Backends (lazy detection)
_HAS_TIMM = False
_HAS_HF = False
_HAS_TORCHVISION = False

try:
    import timm  # type: ignore
    _HAS_TIMM = True
except Exception:
    pass

try:
    from transformers import ViTModel, ViTImageProcessor  # type: ignore
    _HAS_HF = True
except Exception:
    pass

try:
    import torchvision  # type: ignore
    from torchvision.models.vision_transformer import ViT_B_16_Weights  # type: ignore
    _HAS_TORCHVISION = True
except Exception:
    pass


def _default_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


class ViT_B16_Encoder(VisionEncoder):
    """
    Returns patch tokens [B, P, D] (no CLS).
    Tries backends in order: timm -> HuggingFace -> torchvision.

    Input: images in [0,1], arbitrary H,W (will be resized/normalized).
    """

    def __init__(self, device: Optional[torch.device] = None):
        self.device = device or _default_device()
        self.img_size = 224
        self.patch_size = 16

        self.backend = None
        self.model = None
        self.preprocess = None  # for timm/hf
        self.processor = None   # hf image processor
        self.torchvision_weights = None
        self.torchvision_transform = None  # callable if available

        # 1) timm backend
        if _HAS_TIMM and self.model is None:
            try:
                self.model = timm.create_model(
                    "vit_base_patch16_224", pretrained=True
                ).to(self.device)
                self.model.eval()
                cfg = timm.data.resolve_model_data_config(self.model)
                # timm transforms often assume PIL; we'll emulate with mean/std
                self.preprocess = cfg
                self.backend = "timm"
            except Exception:
                self.model = None
                self.backend = None

        # 2) huggingface backend
        if _HAS_HF and self.model is None:
            try:
                self.model = ViTModel.from_pretrained(
                    "google/vit-base-patch16-224"
                ).to(self.device)
                self.model.eval()
                self.processor = ViTImageProcessor.from_pretrained(
                    "google/vit-base-patch16-224"
                )
                self.backend = "hf"
            except Exception:
                self.model = None
                self.backend = None

        # 3) torchvision backend
        if _HAS_TORCHVISION and self.model is None:
            try:
                weights = ViT_B_16_Weights.IMAGENET1K_V1
                self.model = torchvision.models.vit_b_16(weights=weights).to(self.device)
                self.model.eval()
                self.torchvision_weights = weights
                # Prefer official transform pipeline if available in this version
                try:
                    self.torchvision_transform = weights.transforms(antialias=True)
                except Exception:
                    self.torchvision_transform = None
                self.backend = "torchvision"
            except Exception:
                self.model = None
                self.backend = None

        if self.model is None:
            raise RuntimeError(
                "No ViT backend available. Please install one of: "
                "`timm`, `transformers`, or a recent `torchvision`."
            )

    def _resize_normalize(self, images: torch.Tensor) -> torch.Tensor:
        """
        images: [B,3,H,W] in [0,1]
        returns: [B,3,224,224] normalized
        """
        # Torchvision path: if official transform exists, use it per-image.
        if self.backend == "torchvision" and self.torchvision_transform is not None:
            # The weights' transform handles resize/crop/normalize.
            # It expects a single image; map over the batch.
            imgs = []
            for i in range(images.size(0)):
                # transform can accept Tensor in [0,1]
                imgs.append(self.torchvision_transform(images[i].cpu()).to(self.device))
            return torch.stack(imgs, dim=0)

        # Otherwise: manual resize + ImageNet normalization
        x = F.interpolate(images, size=(self.img_size, self.img_size),
                          mode="bilinear", align_corners=False)
        if self.backend == "hf" and self.processor is not None:
            mean = torch.tensor(self.processor.image_mean, device=x.device)[None, :, None, None]
            std = torch.tensor(self.processor.image_std, device=x.device)[None, :, None, None]
        else:
            # timm + torchvision fallback: standard ImageNet stats
            mean = torch.tensor([0.485, 0.456, 0.406], device=x.device)[None, :, None, None]
            std = torch.tensor([0.229, 0.224, 0.225], device=x.device)[None, :, None, None]
        x = (x - mean) / std
        return x

    @torch.no_grad()
    # PATCH in: multivqa/features/encoders/vit_b16.py
# Only the torchvision branch inside `encode()` is changed.

    @torch.no_grad()
    def encode(self, images: torch.Tensor) -> Tuple[torch.Tensor, Tuple[int, int]]:
        images = images.to(self.device)
        x = self._resize_normalize(images)

        # if self.backend == "timm":
        #     out = self.model.forward_features(x)
        #     if isinstance(out, dict) and "x" in out:
        #         seq = out["x"]
        #     else:
        #         seq = out
        #     if seq.size(1) == (self._num_patches() + 1):
        #         seq = seq[:, 1:, :]
        #     feats = seq

        # elif self.backend == "hf":
        #     outputs = self.model(x)
        #     seq = outputs.last_hidden_state
        #     if seq.size(1) == (self._num_patches() + 1):
        #         seq = seq[:, 1:, :]
        #     feats = seq

        if self.backend == "timm":
            out = self.model.forward_features(x)
            if isinstance(out, dict) and "x" in out:
                seq = out["x"]                    # [B, 197, D] typically
            else:
                seq = out                         # [B, 197, D] typically
            exp = self._expected_seq_len_with_cls()
            if seq.size(1) == exp:                # drop CLS if present
                seq = seq[:, 1:, :]
            feats = seq                           # [B, 196, D]

        elif self.backend == "hf":
            outputs = self.model(x)
            seq = outputs.last_hidden_state       # [B, 197, D] typically
            exp = self._expected_seq_len_with_cls()
            if seq.size(1) == exp:                # drop CLS if present
                seq = seq[:, 1:, :]
            feats = seq                           # [B, 196, D]

        else:  # torchvision
            model = self.model
            # Safely reconstruct the encoder path to avoid 196↔197 mismatch:
            # 1) patchify
            tokens = model._process_input(x)                 # [B, 196, D]
            B, P, D = tokens.shape
            # 2) add class token
            cls_tok = model.class_token.expand(B, -1, -1)    # [B, 1, D]
            seq = torch.cat((cls_tok, tokens), dim=1)        # [B, 197, D]
            # 3) add positional embedding (if present)
            if hasattr(model.encoder, "pos_embedding"):
                pos = model.encoder.pos_embedding            # [1, 197, D]
                # guard: match length
                if pos.shape[1] == seq.shape[1]:
                    seq = seq + pos
            # 4) dropouts + transformer layers + final LN
            if hasattr(model.encoder, "dropout"):
                seq = model.encoder.dropout(seq)
            if hasattr(model.encoder, "layers"):
                for blk in model.encoder.layers:
                    seq = blk(seq)
            if hasattr(model.encoder, "ln"):
                seq = model.encoder.ln(seq)
            feats = seq[:, 1:, :]                            # drop CLS -> [B,196,D]

        Hp = Wp = int(math.sqrt(feats.size(1)))
        return feats, (Hp, Wp)
    
    def _num_patches(self) -> int:
        """Default expected number of patch tokens at 224/16 → 14×14=196."""
        return (self.img_size // self.patch_size) ** 2

    def _expected_seq_len_with_cls(self) -> int:
        """Try to read seq length (with CLS) from model; fallback to 197."""
        # torchvision: encoder.pos_embedding: [1, 197, D]
        if self.backend == "torchvision" and hasattr(self.model, "encoder") \
           and hasattr(self.model.encoder, "pos_embedding"):
            return int(self.model.encoder.pos_embedding.shape[1])
        # huggingface: position_embeddings: [1, 197, D]
        if self.backend == "hf" and hasattr(self.model, "embeddings") \
           and hasattr(self.model.embeddings, "position_embeddings"):
            return int(self.model.embeddings.position_embeddings.shape[1])
        # timm: fall back to default 197 (CLS + 196)
        return self._num_patches() + 1