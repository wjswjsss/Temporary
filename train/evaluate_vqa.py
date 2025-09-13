# multivqa/train/evaluate_vqa.py
"""
End-to-end evaluation on CLEVR subset:
- Loads Q/A
- Loads or fits KMeans on patch features
- Builds tokens (pos/color/saliency)
- Prompts LLM (DeepSeek text) and computes accuracy
Run:
  python -m multivqa.train.evaluate_vqa \
    --images_dir /path/CLEVR_v1.0/images/val \
    --questions   /path/CLEVR_v1.0/questions/CLEVR_val_questions.json \
    --feats_dir   /tmp/clevr_feats_val \
    --fit_k 512 --max_samples 200
"""
import os, argparse, json
import numpy as np
import torch
from tqdm import tqdm
from PIL import Image

from multivqa.data.clevr_dataset import ClevrVQADataset
from multivqa.features.extract_features import to_tensor
from multivqa.features.encoders.vit_b16 import ViT_B16_Encoder
from multivqa.codebooks.kmeans_codebook import KMeansCodebook
from multivqa.tokens.objectify import build_object_tokens
from multivqa.prompting.builder import build_vqa_prompt
from multivqa.llm.deepseek_text import generate

import random
from collections import Counter

def _permute_tokens_line(tokens_line: str) -> str:
    toks = tokens_line.split()
    random.shuffle(toks)
    return " ".join(toks)

_PARAPHRASES = [
    "Answer strictly using the object fields.",
    "Use equality on color/shape/size/material only; no world knowledge.",
    "Return a single token answer; do not explain."
]
def _paraphrase_prompt(prompt: str) -> str:
    # Very light prompt jitter: append one of the short reminders.
    return prompt + "\n" + random.choice(_PARAPHRASES)

# --- KEEP this module-level block as-is (top of file) ---
import time
api_calls = 0
cache_hits = 0
cache = {}
cache_fp = None  # set inside main()

def cached_generate(prompt: str, temperature: float | None = None, max_tokens: int | None = None, verbose: bool = False):
    global api_calls, cache_hits, cache, cache_fp
    if cache_fp and prompt in cache:
        cache_hits += 1
        if verbose and cache_hits % 20 == 0:
            print(f"[cache] hits so far: {cache_hits}")
        return cache[prompt]

    t0 = time.time()
    ans = generate(prompt, temperature=temperature, max_tokens=max_tokens)  # <-- pass through
    dt = time.time() - t0
    api_calls += 1
    if verbose:
        print(f"[api] call #{api_calls} took {dt:.2f}s")

    if cache_fp:
        with open(cache_fp, "a") as f:
            f.write(json.dumps({"prompt": prompt, "answer": ans}) + "\n")
        cache[prompt] = ans
    return ans

# --- add near the top of evaluate_vqa.py (after imports), once ---
COLOR_ALIASES = {
    "magenta": "purple",
    "grey": "gray",
    "dark gray": "gray",
    "light gray": "gray",
}
def norm_color(s: str) -> str:
    s = str(s).strip().lower()
    return COLOR_ALIASES.get(s, s)

# def load_or_extract(image_path: str, feats_dir: str, enc: ViT_B16_Encoder):
#     base = os.path.splitext(os.path.basename(image_path))[0]
#     pt_fp = os.path.join(feats_dir, f"{base}.pt")
#     if os.path.exists(pt_fp):
#         obj = torch.load(pt_fp, map_location="cpu")
#         feats = obj["feats"].float()        # [P,D]
#         Hp, Wp = obj["grid"]
#         rgb_means = obj["rgb_means"]        # [P,3]
#         return feats, (Hp, Wp), rgb_means
#     # else extract on the fly
#     img = Image.open(image_path).convert("RGB")
#     feats, (Hp, Wp) = enc.encode(to_tensor(img).unsqueeze(0))
#     feats = feats[0].cpu()
#     # approximate RGB per patch (optional)
#     small = img.resize((Wp, Hp), Image.BILINEAR)
#     rgb_means = np.asarray(small).astype(np.float32) / 255.0
#     rgb_means = rgb_means.reshape(Hp*Wp, 3)
#     return feats, (Hp, Wp), rgb_means

# PATCH: multivqa/train/evaluate_vqa.py
# Replace your current load_or_extract() with this robust version.

def load_or_extract(image_path: str, feats_dir: str, enc: ViT_B16_Encoder):
    import os, numpy as np, torch
    from PIL import Image
    from multivqa.features.extract_features import to_tensor

    base = os.path.splitext(os.path.basename(image_path))[0]
    pt_fp  = os.path.join(feats_dir, f"{base}.pt")
    npz_fp = os.path.join(feats_dir, f"{base}.npz")

    # 1) Prefer NPZ (safe & compact)
    if os.path.exists(npz_fp):
        data = np.load(npz_fp, allow_pickle=True)
        feats_np = data["feats"]                 # [P,D] numpy
        grid_np  = data["grid"]                  # (Hp,Wp)
        rgb_means = data["rgb_means"]            # [P,3] numpy
        feats = torch.from_numpy(feats_np).float()
        Hp, Wp = int(grid_np[0]), int(grid_np[1])
        return feats, (Hp, Wp), rgb_means

    # 2) Fallback: try .pt with weights_only=False (PyTorch 2.6 default changed)
    if os.path.exists(pt_fp):
        try:
            obj = torch.load(pt_fp, map_location="cpu", weights_only=False)
        except TypeError:
            # Older torch without weights_only kw
            obj = torch.load(pt_fp, map_location="cpu")
        except Exception as e:
            # Safety allowlist in case torch complains about numpy globals
            import torch.serialization as ts
            try:
                ts.add_safe_globals([__import__("numpy")._core.multiarray._reconstruct])  # trust your own files
                obj = torch.load(pt_fp, map_location="cpu", weights_only=False)
            except Exception as e2:
                raise RuntimeError(f"Failed to load {pt_fp}: {e2}") from e
        feats = obj["feats"].float()             # [P,D] torch tensor
        Hp, Wp = obj["grid"]
        rgb_means = obj["rgb_means"]             # [P,3] numpy
        return feats, (Hp, Wp), rgb_means

    # 3) Else extract on-the-fly (slow path)
    img = Image.open(image_path).convert("RGB")
    feats, (Hp, Wp) = enc.encode(to_tensor(img).unsqueeze(0))
    feats = feats[0].cpu()
    small = img.resize((Wp, Hp), Image.BILINEAR)
    rgb_means = np.asarray(small).astype(np.float32) / 255.0
    rgb_means = rgb_means.reshape(Hp*Wp, 3)
    return feats, (Hp, Wp), rgb_means

def normalize_rows(x: torch.Tensor) -> torch.Tensor:
    return x / (x.norm(dim=-1, keepdim=True) + 1e-8)

def is_positive(answer: str) -> bool:
    return answer.strip().lower() in {"yes", "true", "1"}

# PATCH: multivqa/train/evaluate_vqa.py
# Add CLI flags to fit KMeans on a *separate* split (your mini-train) and to cache LLM calls.

def main():
    
    global cache_fp, cache  # <-- refer to module-level vars
    ap = argparse.ArgumentParser()
    ap.add_argument("--images_dir", required=True, help="Eval images dir (e.g., CLEVR_mini/images/val)")
    ap.add_argument("--questions", required=True, help="Eval questions json")
    ap.add_argument("--feats_dir", required=True, help="Eval features dir (.npz/.pt)")
    ap.add_argument("--fit_images_dir", required=False, default=None, help="Images dir used to FIT KMeans (e.g., CLEVR_mini/images/train)")
    ap.add_argument("--fit_filelist", required=False, default=None, help="Optional txt file of image names for fitting KMeans (e.g., CLEVR_mini/images/train.txt)")
    ap.add_argument("--fit_feats_dir", required=False, default=None, help="Features dir for fit split; if missing, will extract on-the-fly")
    ap.add_argument("--fit_k", type=int, default=512)
    ap.add_argument("--max_samples", type=int, default=200)
    ap.add_argument("--tokens_cap", type=int, default=32)
    ap.add_argument("--cache_answers", type=str, default=None, help="Optional path to jsonl cache of {prompt,answer}")
    # inside main() argparse block
    ap.add_argument("--use_attr_head", action="store_true",
                    help="Use trained attribute head for color/shape/size")
    ap.add_argument("--attr_ckpt", type=str, default=None,
                    help="Attr head checkpoint; overrides $ATTR_HEAD_CKPT")
    ap.add_argument("--no_cache", action="store_true", help="Disable answer caching")
    ap.add_argument("--verbose", action="store_true", help="Print debug info")
    ap.add_argument("--failures_out", type=str, default="eval_failures.jsonl",
                help="Path to write JSONL rows for mispredicted samples (written incrementally).")
    ap.add_argument("--successes_out", type=str, default=None,
                    help="Optional JSONL for correct samples.")
    ap.add_argument("--dump_prompts", action="store_true",
                    help="Include full prompt in the logs (can be large).")
    ap.add_argument("--vote_k", type=int, default=1,
                help="How many answers to sample for voting (>=1).")
    ap.add_argument("--vote_temp", type=float, default=0.6,
                    help="Sampling temperature for voting mode.")
    ap.add_argument("--vote_mode", type=str, default="sample",
                    choices=["sample", "permute", "paraphrase"],
                    help="How to create diversity among the K votes.")
    ap.add_argument("--log_votes", action="store_true",
                    help="Log vote distribution per example.")
    args = ap.parse_args()

    # Open the output files once (right after parsing args)
    fails_fp = os.path.expanduser(args.failures_out) if args.failures_out else None
    succs_fp = os.path.expanduser(args.successes_out) if args.successes_out else None
    fail_f = open(fails_fp, "w") if fails_fp else None
    succ_f = open(succs_fp, "w") if succs_fp else None

    # Resolve adapter checkpoint if requested
    if args.use_attr_head:
        if args.attr_ckpt:
            os.environ["ATTR_HEAD_CKPT"] = os.path.expanduser(args.attr_ckpt)
        elif "ATTR_HEAD_CKPT" not in os.environ:
            raise SystemExit("`--use_attr_head` set but no --attr_ckpt and no $ATTR_HEAD_CKPT found.")

    os.makedirs(args.feats_dir, exist_ok=True)
    if args.fit_feats_dir:
        os.makedirs(args.fit_feats_dir, exist_ok=True)

    # Dataset (EVAL)
    ds = ClevrVQADataset(args.images_dir, args.questions, max_samples=args.max_samples)

    # Encoder (used only when a feature file is missing)
    enc = ViT_B16_Encoder()

    # --------- Fit KMeans on TRAIN (or fallback to first 200 eval items) ----------
    pool = []
    def _gather_from_dir(img_dir, filelist, feats_dir_for_fit):
        # gather features from a dir (optionally with a file list)
        import numpy as np
        paths = []
        if filelist and os.path.exists(filelist):
            with open(filelist) as f:
                names = [ln.strip() for ln in f if ln.strip()]
            paths = [os.path.join(img_dir, n) for n in names]
        else:
            paths = sorted([os.path.join(img_dir, p) for p in os.listdir(img_dir)
                            if p.endswith(".png") or p.endswith(".jpg")])
        # limit to ~200 images for speed
        for ip in paths[:200]:
            feats, _, _ = load_or_extract(ip, feats_dir_for_fit or args.feats_dir, enc)
            pool.append(feats.numpy())  # [P, D]

    if args.fit_images_dir:
        _gather_from_dir(args.fit_images_dir, args.fit_filelist, args.fit_feats_dir)
    else:
        # fallback: fit on first 200 eval samples (what you had before)
        for i in range(min(len(ds), 200)):
            _, _, _, _, ip = ds[i]
            feats, _, _ = load_or_extract(ip, args.feats_dir, enc)
            pool.append(feats.numpy())

    X = np.concatenate(pool, axis=0) if pool else np.zeros((1, 768), dtype=np.float32)

    # Fit KMeans
    cb = KMeansCodebook(k=args.fit_k, batch_size=2048, seed=42)
    cb.fit(X)

    # --------- Optional: answer cache to save API calls ----------
    cache = {}
    cache_fp = None if args.no_cache else args.cache_answers   # <-- set the module-level path
    if cache_fp and os.path.exists(cache_fp):
        # import json
        with open(cache_fp, "r") as f:
            for line in f:
                try:
                    rec = json.loads(line)
                    cache[rec["prompt"]] = rec["answer"]
                except Exception:
                    pass
    # def cached_generate(prompt: str):
    #     if cache_fp and prompt in cache:
    #         return cache[prompt]
    #     ans = generate(prompt)
    #     if cache_fp:
    #         import json
    #         with open(cache_fp, "a") as f:
    #             f.write(json.dumps({"prompt": prompt, "answer": ans}) + "\n")
    #         cache[prompt] = ans
    #     return ans

    # --------- Metrics ----------
    correct = 0
    total = 0
    per_type_total = {"count": 0, "exist": 0, "query_color": 0}
    per_type_correct = {"count": 0, "exist": 0, "query_color": 0}

    # Evaluate
    for i in tqdm(range(len(ds)), desc="Evaluating"):
        img_pil, question, answer, qtype, ip = ds[i]
        feats, (Hp, Wp), rgb_means = load_or_extract(ip, args.feats_dir, enc)  # [P,D], (Hp,Wp), [P,3]

        # Build object tokens directly from per-patch RGB means
        rgb01 = rgb_means.astype("float32")  # [P,3] in [0,1]
        toks = build_object_tokens(
            rgb_means01=rgb01,
            Hp=Hp,
            Wp=Wp,
            max_tokens=args.tokens_cap,
            question=question,
            feats_patch=feats.numpy() if args.use_attr_head else None,  # <-- crucial
        )
        if args.verbose and i == 0:
            print("[debug] first token line:", " ".join(toks))
        
        line = " ".join(toks)
        base_prompt = build_vqa_prompt(line, question, fewshots=0, qtype=qtype)
        
        def make_variant_prompt():
            if args.vote_mode == "permute":
                return build_vqa_prompt(_permute_tokens_line(line), question, fewshots=0, qtype=qtype)
            elif args.vote_mode == "paraphrase":
                return _paraphrase_prompt(base_prompt)
            else:  # "sample"
                return base_prompt
        
        t_call = time.perf_counter()

        prompts_used = []
        if args.vote_k <= 1:
            pred = cached_generate(base_prompt, temperature=0.0, max_tokens=4, verbose=args.verbose)
            votes_raw = [pred]
            prompts_used = [base_prompt]
        else:
            votes_raw = []
            prompts_used = []
            for _ in range(args.vote_k):
                p = make_variant_prompt()
                prompts_used.append(p)
                v = cached_generate(p, temperature=args.vote_temp, max_tokens=4, verbose=args.verbose)
                votes_raw.append(str(v).strip())
        
        latency = time.perf_counter() - t_call
        
        # --- normalize + majority vote ---
        if qtype == "count":
            import re
            def norm(a):
                m = re.search(r"\d+", a)
                return m.group(0) if m else "0"
        elif qtype == "exist":
            def norm(a):
                low = a.lower()
                return "Yes" if low.startswith("y") else "No"
        else:  # query_color
            def norm(a):
                return norm_color(a)
        
        votes_norm = [norm(v) for v in votes_raw]
        pred = Counter(votes_norm).most_common(1)[0][0]
        if args.log_votes and args.vote_k > 1:
            print(f"[votes] {Counter(votes_norm)} -> {pred}")

        # Scoring
        if qtype == "count":
            import re
            m = re.search(r"\d+", str(pred))
            pred_norm = m.group(0) if m else "0"
            ok = (pred_norm == str(answer))
        elif qtype == "exist":
            ok = (str(pred).strip().lower().startswith("y")) == (str(answer).strip().lower() in {"yes","true","1"})
        else:  # query_color
            pred_norm = norm_color(pred)
            ans_norm = norm_color(answer)
            ok = (pred_norm == ans_norm)

        correct += int(ok)
        total += 1
        if qtype in per_type_total:
            per_type_total[qtype] += 1
            per_type_correct[qtype] += int(ok)

        # Build a per-sample record
        rec = {
            "image": os.path.basename(ip),
            "qtype": qtype,
            "question": question,
            "gt": answer,
            "pred_raw": str(pred),
            "pred_norm": (pred_norm if qtype != "exist" else ("Yes" if str(pred).strip().lower().startswith("y") else "No")) if 'pred_norm' in locals() else str(pred),
            "correct": bool(ok),
            "tokens": toks,
            "tokens_cap": args.tokens_cap,
            "use_attr_head": bool(args.use_attr_head),
            "attr_ckpt": os.environ.get("ATTR_HEAD_CKPT", None),
            # NEW: prompt length(s)
            "prompt_len": len(base_prompt) if args.vote_k <= 1 else max(len(pp) for pp in prompts_used),
            "api_latency_s": round(latency, 4),
        }
        # Save vote distribution in your per-sample record
        if args.vote_k > 1:
                rec["votes_raw"] = votes_raw
                rec["votes_norm"] = votes_norm
            
        # Optionally include full prompt (can be large)
        if args.dump_prompts:
            rec["prompt"] = prompt
        
        # Write JSONL incrementally
        if not ok and fail_f:
            fail_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        elif ok and succ_f:
            succ_f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    # ------very end of main() -----
    if fail_f: fail_f.close()
    if succ_f: succ_f.close()
    print(f"[errorlog] wrote failures to: {fails_fp}" if fail_f else "[errorlog] (no failures file)")
    if succ_f: print(f"[errorlog] wrote successes to: {succs_fp}")

    # Cache hits stat
    print(f"[stats] api_calls={api_calls}, cache_hits={cache_hits}")

    acc = correct / max(1, total)
    print(f"Accuracy on {total} samples: {acc:.3f}")
    print("Per-type accuracy:")
    for t in per_type_total:
        if per_type_total[t]:
            pct = per_type_correct[t] / per_type_total[t]
            print(f"  {t}: {pct:.3f} ({per_type_correct[t]}/{per_type_total[t]})")

if __name__ == "__main__":
    main()
