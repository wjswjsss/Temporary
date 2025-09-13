# multivqa/tokens/objectify.py
import os, numpy as np, torch
from .colors import cname_from_rgb01, rgb01_to_hsv01
from .grouping import group_by_color_adjacency
# from multivqa.learn.attr_head import AttrHead, COLOR_VOCAB, SHAPE_VOCAB, SIZE_VOCAB
from multivqa.learn.attr_head import (
    AttrHead,
    COLOR_VOCAB, SHAPE_VOCAB, SIZE_VOCAB, MATERIAL_VOCAB   # <-- add this
)

# ---------------- existing helpers kept ----------------
def derive_patch_colors(rgb_means01: np.ndarray) -> list[str]:
    return [cname_from_rgb01(float(r), float(g), float(b)) for r,g,b in rgb_means01]

def size_bin(area: int, Hp: int, Wp: int) -> str:
    total = Hp*Wp
    f = area / max(1, total)
    if f < 0.02:  return "tiny"
    if f < 0.06:  return "small"
    if f < 0.12:  return "medium"
    return "large"

def shape_proxy(idxs: list[int], Hp: int, Wp: int) -> str:
    ys = np.array([i//Wp for i in idxs], dtype=np.float32)
    xs = np.array([i% Wp for i in idxs], dtype=np.float32)
    X = np.stack([xs, ys], axis=1)
    Xc = X - X.mean(0, keepdims=True)
    cov = (Xc.T @ Xc) / max(1, len(idxs)-1)
    w, _ = np.linalg.eig(cov + 1e-6*np.eye(2))
    lam = np.sort(np.real(w))
    ar = np.sqrt(lam[1] / max(lam[0], 1e-6))
    if ar < 1.2:   return "round"
    if ar < 1.8:   return "square"
    return "elongated"

def shiny_flag(idxs: list[int], rgb_means01: np.ndarray) -> str:
    hsv = np.array([rgb01_to_hsv01(*rgb_means01[i]) for i in idxs], dtype=np.float32)
    s, v = hsv[:,1], hsv[:,2]
    cond = (v.mean() > 0.65) and (s.std() < 0.12)
    return "yes" if cond else "no"

# ---------------- NEW: lazy-load the adapter ----------------
_ATTR = None  # (model, device) or None
def _get_attr_head():
    global _ATTR
    if _ATTR is not None:
        return _ATTR
    ckpt = os.getenv("ATTR_HEAD_CKPT", "")
    if not ckpt or not os.path.exists(ckpt):
        return None
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    m = AttrHead().to(dev)
    m.load_state_dict(torch.load(ckpt, map_location=dev)["state_dict"])
    m.eval()
    _ATTR = (m, dev)
    return _ATTR

def _predict_attrs_from_pool(pool_vec: np.ndarray):
    pair = _get_attr_head()
    if pair is None:
        return None
    m, dev = pair
    with torch.no_grad():
        x = torch.tensor(pool_vec[None], dtype=torch.float32, device=dev)  # [1,D]
        out = m(x)
        col = COLOR_VOCAB[int(out["color"].argmax(-1))]
        shp = SHAPE_VOCAB[int(out["shape"].argmax(-1))]
        siz = SIZE_VOCAB[int(out["size"].argmax(-1))]
        mat = MATERIAL_VOCAB[int(out["material"].argmax(-1))]   # <-- NEW
    return col, shp, siz, mat

# ---------------- PATCHED: now uses adapter when available ----------------

# multivqa/tokens/objectify.py
def is_background_group(g, Hp, Wp, rgb_means01, sat_thresh=0.18, frac_thresh=0.45):
    area = g["size"]            # #patches in group
    frac = area / float(Hp*Wp)
    if frac < frac_thresh:
        return False
    # low mean saturation → floor/sky/plane
    from .colors import rgb01_to_hsv01
    hsv = np.array([rgb01_to_hsv01(*rgb_means01[i]) for i in g["idxs"]], dtype=np.float32)
    sat_mean = float(hsv[:,1].mean())
    return sat_mean < sat_thresh

def build_object_tokens(
    rgb_means01: np.ndarray,
    Hp: int, Wp: int,
    max_tokens: int,
    question: str = "",
    feats_patch: np.ndarray | None = None,  # [P,D] ViT patch feats (optional; needed for adapter)
) -> list[str]:
    # 1) patch → coarse colors (for grouping)
    patch_colors = derive_patch_colors(rgb_means01)

    # 2) group patches into objects
    groups = group_by_color_adjacency(patch_colors, Hp, Wp)

    # 3) remove background-ish mega components (optional but recommended)
    groups = [g for g in groups if not is_background_group(g, Hp, Wp, rgb_means01)]

    # 4) question-aware ordering by color mention + size
    want = None
    ql = question.lower()
    for w in ["red","green","blue","yellow","purple","cyan","brown","gray","black","white", "grey"]:
        if w in ql:
            want = "gray" if w == "grey" else w   # normalize to "gray" 
            break

    def score(g):
        s = g["size"]
        if want and g["color"] == want:
            s += 1e6
        return -s

    groups = sorted(groups, key=score)[:max_tokens]

    # 5) build tokens (adapter first; fall back to heuristics)
    toks = []
    for i, g in enumerate(groups):
        x0, y0, x1, y1 = g["bbox"]
        cx, cy = g["center"]
        area   = g["size"]

        pred = None
        if feats_patch is not None:
            pool = feats_patch[g["idxs"]].mean(0)  # [D]
            pred = _predict_attrs_from_pool(pool)  # now returns (col, shp, sz, mat)

        if pred is not None:
            col, shp, sz, mat = pred
        else:
            # Heuristic fallbacks ONLY if adapter not available
            col = g["color"]
            # if you still keep these heuristics around:
            sz  = size_bin(area, Hp, Wp)                  # tiny/small/medium/large
            shp = shape_proxy(g["idxs"], Hp, Wp)          # round/square/elongated
            # material fallback via the old shiny heuristic (optional):
            mat = "metal" if shiny_flag(g["idxs"], rgb_means01) == "yes" else "rubber"

        toks.append(
            f"obj_{i}[c:{col},shape:{shp},size:{sz},material:{mat},"
            f"bbox:x{x0}y{y0}x{x1}y{y1},center:x{cx:.1f}y{cy:.1f}]"
        )
    return toks

