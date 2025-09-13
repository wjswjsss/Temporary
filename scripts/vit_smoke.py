# multivqa/scripts/vit_smoke.py
"""
Quick smoke test for ViT-B/16 encoder.
- Generates random images in [0,1]
- Runs encoder and prints feature shape [B,P,D] and grid size
Run:
  python -m multivqa.scripts.vit_smoke
"""
import torch
from multivqa.features.encoders.vit_b16 import ViT_B16_Encoder

def main():
    B = 2
    images = torch.rand(B, 3, 256, 320)  # arbitrary size, will be resized to 224x224
    enc = ViT_B16_Encoder()
    feats, grid = enc.encode(images)
    print("Backend OK.")
    print("Features shape:", tuple(feats.shape))  # e.g., [2, 196, 768]
    print("Grid (Hp, Wp):", grid)

if __name__ == "__main__":
    main()
