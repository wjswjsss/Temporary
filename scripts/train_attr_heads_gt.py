# multivqa/scripts/train_attr_heads_gt.py
import os, argparse, numpy as np, torch, torch.nn.functional as F
from tqdm import tqdm
from multivqa.train.evaluate_vqa import load_or_extract
from multivqa.features.encoders.vit_b16 import ViT_B16_Encoder
from multivqa.tokens.colors import cname_from_rgb01
from multivqa.tokens.grouping import group_by_color_adjacency
from multivqa.tokens.match_gt import match_groups_to_gt
from multivqa.data.clevr_scenes import load_scenes
from multivqa.learn.attr_head import (
    AttrHead,
    COLOR_VOCAB, SHAPE_VOCAB, SIZE_VOCAB, MATERIAL_VOCAB,
    IDX_COLOR, IDX_SHAPE, IDX_SIZE, IDX_MATERIAL,
)

def list_images(d):
    return sorted([os.path.join(d,f) for f in os.listdir(d) if f.endswith(('.png','.jpg'))])

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images_dir", required=True)
    ap.add_argument("--feats_dir", required=True)
    ap.add_argument("--scenes_json", required=True)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--bs", type=int, default=256)
    ap.add_argument("--save", type=str, default="ckpts/attr_head_gt.pt")
    ap.add_argument("--strict_cache", action="store_true")
    ap.add_argument("--device", type=str, default="auto", choices=["auto","cpu","cuda"])
    args = ap.parse_args()

    dev = torch.device("cuda" if (args.device=="auto" and torch.cuda.is_available()) else args.device)
    print(f"[train_attr_heads_gt] device: {dev}")

    gt_map = load_scenes(args.scenes_json)
    imgs = list_images(args.images_dir)
    print(f"[train_attr_heads_gt] scenes={len(gt_map)} images={len(imgs)}")

    model = AttrHead().to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=1e-6)

    X, y_color, y_shape, y_size, y_mat = [], [], [], [], []
    enc = None
    for ip in tqdm(imgs, desc="Prep", unit="img"):
        try:
            feats, (Hp,Wp), rgb = load_or_extract(ip, args.feats_dir, enc if enc else None)
        except Exception:
            if args.strict_cache: continue
            if enc is None:
                enc = ViT_B16_Encoder()
                feats, (Hp,Wp), rgb = load_or_extract(ip, args.feats_dir, enc)
            else:
                raise

        patch_colors = [cname_from_rgb01(float(r),float(g),float(b)) for r,g,b in rgb]
        groups = group_by_color_adjacency(patch_colors, Hp, Wp)
        if not groups: continue

        gt_objs = gt_map.get(os.path.basename(ip), [])
        if not gt_objs: continue

        g2t, _ = match_groups_to_gt(groups, Hp, Wp, gt_objs)
        for gi, ti in enumerate(g2t):
            if ti < 0: continue
            obj_feat = feats[groups[gi]["idxs"]].mean(0).numpy()
            o = gt_objs[ti]
            col = o["color"]
            shp = o["shape"]       # sphere|cube|cylinder
            siz = o["size"]        # small|large
            mat = o["material"]    # metal|rubber
            # keep only values in our vocab (colors=8 CLEVR colors)
            if (col in IDX_COLOR) and (shp in IDX_SHAPE) and (siz in IDX_SIZE) and (mat in IDX_MATERIAL):
                X.append(obj_feat)
                y_color.append(IDX_COLOR[col])
                y_shape.append(IDX_SHAPE[shp])
                y_size.append(IDX_SIZE[siz])
                y_mat.append(IDX_MATERIAL[mat])

    print(f"[train_attr_heads_gt] objects: {len(X)}")
    if not X:
        print("[train_attr_heads_gt] no samples; check paths.")
        return

    X = torch.tensor(np.stack(X), dtype=torch.float32).to(dev)
    y_color = torch.tensor(y_color, dtype=torch.long).to(dev)
    y_shape = torch.tensor(y_shape, dtype=torch.long).to(dev)
    y_size  = torch.tensor(y_size,  dtype=torch.long).to(dev)
    y_mat   = torch.tensor(y_mat,   dtype=torch.long).to(dev)

    dl = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(X, y_color, y_shape, y_size, y_mat),
        batch_size=args.bs, shuffle=True, drop_last=False
    )

    best_loss = float("inf")
    best_path = os.path.expanduser(args.save)
    os.makedirs(os.path.dirname(best_path), exist_ok=True)

    for ep in range(args.epochs):
        model.train()
        tot = 0.0
        for xb, yc, ys, yz, ym in tqdm(dl, desc=f"Train ep{ep+1}"):
            out = model(xb)
            loss = (
                F.cross_entropy(out["color"], yc) +
                0.7*F.cross_entropy(out["shape"], ys) +
                0.7*F.cross_entropy(out["size"],  yz) +
                0.7*F.cross_entropy(out["material"], ym)
            )
            opt.zero_grad(); loss.backward(); opt.step()
            tot += float(loss)
        avg = tot/len(dl)
        print(f"[train_attr_heads_gt] epoch {ep+1} loss {avg:.4f}")
        if avg < best_loss:
            best_loss = avg
            torch.save({"state_dict": model.state_dict()}, best_path)
            print(f"[train_attr_heads_gt] saved best -> {best_path} (loss={best_loss:.4f})")
        sched.step()

    print(f"[train_attr_heads_gt] done. best={best_loss:.4f} at {best_path}")

if __name__ == "__main__":
    main()
