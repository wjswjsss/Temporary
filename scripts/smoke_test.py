# multivqa/scripts/smoke_test.py
"""
End-to-end smoke test with FAKE features (no images):
- Create random patch features & synthetic RGB per patch
- Fit KMeans on pooled patches
- Build tokens (pos/color/saliency)
- Build prompt and query a dummy DeepSeek-Text wrapper
Run: python multivqa/scripts/smoke_test.py
"""
import numpy as np
from multivqa.codebooks.kmeans_codebook import KMeansCodebook
from multivqa.tokens.meta import pos_bins, coarse_color_bins, saliency_simple
from multivqa.tokens.formatter import format_tokens, tokens_to_textline
from multivqa.prompting.builder import build_vqa_prompt
from multivqa.llm.deepseek_text import generate

def main():
    rng = np.random.default_rng(0)
    B, P, D = 2, 49, 128   # 7x7 grid, 128-dim fake features
    # Fake features (normalize for saliency)
    F = rng.normal(size=(B, P, D)).astype(np.float32)
    Fn = F / (np.linalg.norm(F, axis=-1, keepdims=True) + 1e-8)
    # Fake per-patch RGB means in [0,1], bias some to be 'red high' (cr3)
    RGB = rng.random((B, P, 3)).astype(np.float32)
    RGB[0, :3, 0] = 0.95  # first 3 patches: high red

    # Fit KMeans on pooled patches
    cb = KMeansCodebook(k=64, batch_size=256, seed=42)
    X = F.reshape(-1, D)
    cb.fit(X)
    idx = cb.encode(F)  # [B,P]

    # Build tokens for sample b=0
    grid_hw = (7, 7)
    pos = pos_bins(grid_hw, P)           # [P,2]
    color = coarse_color_bins(RGB[0], n_bins=4)   # [P,3]
    sal = saliency_simple(Fn[0])         # [P]
    toks = format_tokens(idx[0], pos, color, sal, max_tokens=16)
    line = tokens_to_textline(toks)

    question = "How many red objects?"
    prompt = build_vqa_prompt(line, question, fewshots=2)
    ans = generate(prompt)  # dummy generator
    print("TOKENS:", line)
    print("Q:", question)
    print("LLM_ans:", ans)

if __name__ == "__main__":
    main()
