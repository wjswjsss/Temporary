# multivqa/tokens/formatter.py
from typing import List, Dict
import numpy as np

# def format_tokens(
#     indices: np.ndarray,          # [P]
#     pos: np.ndarray,              # [P,2] xb,yb
#     color_bins: np.ndarray,       # [P,3] r,g,b  0..(n-1)
#     saliency: np.ndarray,         # [P]
#     max_tokens: int = 32,
# ) -> List[str]:
#     """
#     Create compact textual tokens: e.g., "v_123[x3y1,cr3cg0cb1]"
#     """
#     P = indices.shape[0]
#     order = np.argsort(-saliency)[: min(max_tokens, P)]  # top-K salient
#     toks = []
#     for p in order:
#         xb, yb = int(pos[p,0]), int(pos[p,1])
#         r, g, b = color_bins[p].tolist()
#         toks.append(f"v_{int(indices[p])}[x{xb}y{yb},cr{r}cg{g}cb{b}]")
#     return toks

# def tokens_to_textline(tokens: List[str], sep: str = " ") -> str:
#     return sep.join(tokens)

# def pack_token_bundle(tokens: List[str]) -> Dict[str, str]:
#     """Return dict for prompt builder."""
#     return {
#         "visual_tokens": tokens_to_textline(tokens),
#         "token_count": str(len(tokens)),
#     }

# multivqa/tokens/formatter.py  (augment token with color name)
# from .colors import rgbbins_to_colorname

def format_tokens(
    indices, pos, color_bins, saliency, max_tokens=32, add_color_name=True
):
    P = indices.shape[0]
    order = np.argsort(-saliency)[: min(max_tokens, P)]
    toks = []
    for p in order:
        xb, yb = int(pos[p,0]), int(pos[p,1])
        r, g, b = color_bins[p].tolist()
        cname = rgbbins_to_colorname(r,g,b) if add_color_name else ""
        ctag = f"cr{r}cg{g}cb{b}"
        if add_color_name:
            toks.append(f"v_{int(indices[p])}[x{xb}y{yb},{ctag},cname:{cname}]")
        else:
            toks.append(f"v_{int(indices[p])}[x{xb}y{yb},{ctag}]")
    return toks