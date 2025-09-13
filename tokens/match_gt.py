# multivqa/tokens/match_gt.py
import numpy as np

def scale_gt_center_to224(cx_px, cy_px, orig_w=480, orig_h=320, out_w=224, out_h=224):
    """CLEVR v1 images are 320h x 480w by default. Adjust if yours differ."""
    # If your files are 320x480 (HxW), use those dims. Many distributions are 320x480.
    sx = out_w / float(orig_w)
    sy = out_h / float(orig_h)
    return cx_px * sx, cy_px * sy

def center224_to_patch(cx_224, cy_224, Hp, Wp, out_w=224, out_h=224):
    px = np.clip(int(round(cx_224 / (out_w / Wp))), 0, Wp - 1)
    py = np.clip(int(round(cy_224 / (out_h / Hp))), 0, Hp - 1)
    return px, py

def iou_1d(a0,a1,b0,b1):
    inter = max(0, min(a1,b1)-max(a0,b0)+1)
    denom = (a1-a0+1)+(b1-b0+1)-inter
    return inter/denom if denom>0 else 0.0

def match_groups_to_gt(groups, Hp, Wp, gt_objs, orig_w=480, orig_h=320, max_dist_patches=4.0):
    """
    groups: list from group_by_color_adjacency(...) with keys:
            color, idxs, bbox(x0,y0,x1,y1), center(x,y), size
    gt_objs: list of dicts from scenes.json (for that image)
    Returns: list of (group_idx, gt_idx) matches, -1 if unmatched.
    """
    # compute centers for groups in patch coords
    g_centers = np.array([g["center"] for g in groups], dtype=float)  # (x,y) in patch space

    # map GT centers to patch coords
    gt_centers = []
    for o in gt_objs:
        cx_px, cy_px, _ = o.get("pixel_coords", [None,None,None])
        if cx_px is None:  # fallback: skip
            gt_centers.append((None,None))
            continue
        cx224, cy224 = scale_gt_center_to224(cx_px, cy_px, orig_w, orig_h, 224, 224)
        gx, gy = center224_to_patch(cx224, cy224, Hp, Wp, 224, 224)
        gt_centers.append((gx, gy))
    gt_centers = np.array(gt_centers, dtype=float)

    # distance matrix in patch units
    D = np.full((len(groups), len(gt_objs)), 1e9, dtype=float)
    for i,(gx,gy) in enumerate(g_centers):
        for j,(hx,hy) in enumerate(gt_centers):
            if np.isnan(hx) or np.isnan(hy): continue
            D[i,j] = np.hypot(gx - hx, gy - hy)

    # greedy matching by nearest neighbor under a threshold
    matches = [(-1,-1)] * 0
    used_g = set(); used_t = set()
    flat = [(D[i,j], i, j) for i in range(D.shape[0]) for j in range(D.shape[1])]
    for d,i,j in sorted(flat):
        if d > max_dist_patches: break
        if i in used_g or j in used_t: continue
        used_g.add(i); used_t.add(j)
        matches.append((i,j))

    # build assignment arrays
    g2t = [-1]*len(groups)
    t2g = [-1]*len(gt_objs)
    for i,j in matches:
        g2t[i] = j; t2g[j] = i
    return g2t, t2g
