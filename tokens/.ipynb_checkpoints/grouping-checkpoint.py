# multivqa/tokens/grouping.py
# 4-neighbor flood-fill to form objects by color label
import numpy as np
from collections import deque

def group_by_color_adjacency(cnames, Hp, Wp):
    P = len(cnames)
    ys, xs = np.divmod(np.arange(P), Wp)
    visited = np.zeros(P, dtype=bool)
    groups = []
    for p in range(P):
        if visited[p]: continue
        c = cnames[p]
        q = deque([p]); visited[p]=True
        member = [p]
        while q:
            u = q.popleft()
            uy, ux = ys[u], xs[u]
            for vy, vx in [(uy-1,ux),(uy+1,ux),(uy,ux-1),(uy,ux+1)]:
                if 0<=vy<Hp and 0<=vx<Wp:
                    v = vy*Wp+vx
                    if not visited[v] and cnames[v]==c:
                        visited[v]=True
                        member.append(v)
                        q.append(v)
        xs_m = xs[member]; ys_m = ys[member]
        groups.append({
            "color": c,
            "idxs": member,
            "bbox": (int(xs_m.min()), int(ys_m.min()), int(xs_m.max()), int(ys_m.max())),
            "center": (float(xs_m.mean()), float(ys_m.mean())),
            "size": len(member)
        })
    return groups
