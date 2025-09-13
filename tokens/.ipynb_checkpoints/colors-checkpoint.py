# multivqa/tokens/colors.py
# Robust HSV-based color naming (basic CLEVR-ish palette)
import numpy as np

ALIASES = {"magenta":"purple","orange":"brown","grey":"gray"}
BASIC = ["red","green","blue","yellow","purple","cyan","brown","gray","black","white"]

def rgb01_to_hsv01(r, g, b):
    R, G, B = float(r), float(g), float(b)
    mx, mn = max(R,G,B), min(R,G,B)
    diff = mx - mn
    # Hue
    if diff == 0: H = 0.0
    elif mx == R: H = (60 * ((G - B) / (diff+1e-12)) + 360) % 360
    elif mx == G: H = (60 * ((B - R) / (diff+1e-12)) + 120) % 360
    else:         H = (60 * ((R - G) / (diff+1e-12)) + 240) % 360
    # Sat, Val
    S = 0.0 if mx == 0 else diff / (mx+1e-12)
    V = mx
    return H/360.0, S, V

def hsv_to_basic(h, s, v):
    # neutral first
    if v < 0.12: return "black"
    if s < 0.12:
        if v > 0.85: return "white"
        return "gray"
    deg = h * 360.0
    if   330 <= deg or deg <  15: base = "red"
    elif  15 <= deg <  45:        base = "orange"
    elif  45 <= deg <  70:        base = "yellow"
    elif  70 <= deg < 170:        base = "green"
    elif 170 <= deg < 200:        base = "cyan"
    elif 200 <= deg < 260:        base = "blue"
    elif 260 <= deg < 290:        base = "purple"
    elif 290 <= deg < 330:        base = "magenta"
    else:                         base = "gray"
    return ALIASES.get(base, base)

def cname_from_rgb01(r, g, b) -> str:
    h,s,v = rgb01_to_hsv01(r,g,b)
    return hsv_to_basic(h,s,v)
