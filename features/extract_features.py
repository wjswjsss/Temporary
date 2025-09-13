# multivqa/features/extract_features.py
"""
CLI: dump ViT patch features for a folder of images (or from a dataset iterator).
Saves .pt files with dict: {'feats':[P,D], 'grid':(Hp,Wp), 'rgb_means':[P,3]}
"""
import os, argparse
from typing import Tuple
import torch
import torchvision.transforms as T
import numpy as np
from PIL import Image

from multivqa.features.encoders.vit_b16 import ViT_B16_Encoder

to_tensor = T.Compose([T.ToTensor()])  # [0,1]

def compute_patch_rgb_means(img: Image.Image, grid: Tuple[int,int]) -> np.ndarray:
    """Approx per-patch RGB mean by resizing to (Hp,Wp) and reading per-cell."""
    Hp, Wp = grid
    small = img.resize((Wp, Hp), Image.BILINEAR)  # note PIL uses (W,H)
    arr = np.asarray(small).astype(np.float32) / 255.0  # [Hp,Wp,3]
    arr = arr.reshape(Hp*Wp, 3)
    return arr

# =========================MAIN is down here==========================+
def main():
    # ap = argparse.ArgumentParser()
    # ap.add_argument("--images_dir", required=True)
    # ap.add_argument("--out_dir", required=True)
    # ap.add_argument("--pattern", default="*.png")   # CLEVR images are .png
    # ap.add_argument("--batch", type=int, default=8)
    # args = ap.parse_args()

    # os.makedirs(args.out_dir, exist_ok=True)
    # enc = ViT_B16_Encoder()
    # paths = sorted([os.path.join(args.images_dir, p) for p in os.listdir(args.images_dir) if p.endswith(".png") or p.endswith(".jpg")])
    ap = argparse.ArgumentParser()
    ap.add_argument("--images_dir", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--pattern", default="*.png")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--filelist", default=None, help="Optional path to txt with one image filename per line")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    enc = ViT_B16_Encoder()

    if args.filelist and os.path.exists(args.filelist):
        with open(args.filelist) as f:
            names = [ln.strip() for ln in f if ln.strip()]
        paths = [os.path.join(args.images_dir, n) for n in names if os.path.exists(os.path.join(args.images_dir, n))]
    else:
        paths = sorted([os.path.join(args.images_dir, p) for p in os.listdir(args.images_dir)
                        if p.endswith(".png") or p.endswith(".jpg")])

    for i in range(0, len(paths), args.batch):
        chunk = paths[i:i+args.batch]
        imgs = [to_tensor(Image.open(p).convert("RGB")) for p in chunk]
        imgs = torch.stack(imgs, dim=0)
        feats, grid = enc.encode(imgs)        # [B, P, D], (Hp,Wp)
        B, P, D = feats.shape
        feats_cpu = feats.cpu()
        for b, pth in enumerate(chunk):
            rgb_means = compute_patch_rgb_means(Image.open(pth).convert("RGB"), grid)  # [P,3]
            out = {
                "feats": feats_cpu[b],        # [P, D]
                "grid": grid,                 # (Hp, Wp)
                "rgb_means": rgb_means,       # [P, 3]
                "image_path": pth
            }
            base = os.path.splitext(os.path.basename(pth))[0]
            torch.save(out, os.path.join(args.out_dir, f"{base}.pt"))

if __name__ == "__main__":
    main()
