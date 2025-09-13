# multivqa/scripts/make_clevr_subset.py
"""
Create deterministic CLEVR mini-subsets by sampling images and filtering questions.
- Makes (optionally) symlinks for images to save disk.
- Writes filelists (train.txt / val.txt) and mini question JSONs.

Usage:
  python -m multivqa.scripts.make_clevr_subset \
    --base ~/autodl-tmp/datasets/CLEVR_v1.0 \
    --out  ~/autodl-tmp/datasets/CLEVR_mini \
    --n_train 500 --n_val 200 --seed 0 --symlink
"""
import os, json, random, shutil, argparse
from pathlib import Path

KEEP_QSTR = ['how many', 'what color', 'are there', 'is there', 'any']

def sample_images(images_dir, n, seed):
    imgs = sorted([p for p in os.listdir(images_dir) if p.endswith('.png') or p.endswith('.jpg')])
    rnd = random.Random(seed)
    rnd.shuffle(imgs)
    return imgs[:n]

def filter_questions(qjson_path, allowed_images):
    with open(qjson_path, 'r') as f:
        js = json.load(f)
    allowed = set(allowed_images)
    out = {'questions': [], 'info': js.get('info',{})}
    for q in js['questions']:
        ql = q['question'].lower()
        if any(k in ql for k in KEEP_QSTR) and q['image_filename'] in allowed:
            out['questions'].append(q)
    return out

def write_list(fp, names):
    with open(fp, 'w') as f:
        for n in names:
            f.write(n + '\n')

def maybe_link_copy(src_dir, dst_dir, names, symlink=True):
    os.makedirs(dst_dir, exist_ok=True)
    for n in names:
        s = os.path.join(src_dir, n)
        d = os.path.join(dst_dir, n)
        if os.path.exists(d): continue
        if symlink:
            os.symlink(s, d)
        else:
            shutil.copy2(s, d)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--base', required=True)  # .../CLEVR_v1.0
    ap.add_argument('--out', required=True)   # .../CLEVR_mini
    ap.add_argument('--n_train', type=int, default=500)
    ap.add_argument('--n_val', type=int, default=200)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--symlink', action='store_true')
    args = ap.parse_args()

    base = Path(os.path.expanduser(args.base))
    out  = Path(os.path.expanduser(args.out))
    (out / 'images' / 'train').mkdir(parents=True, exist_ok=True)
    (out / 'images' / 'val').mkdir(parents=True, exist_ok=True)
    (out / 'questions').mkdir(parents=True, exist_ok=True)

    # sample images
    train_imgs = sample_images(str(base/'images'/'train'), args.n_train, args.seed)
    val_imgs   = sample_images(str(base/'images'/'val'),   args.n_val,   args.seed)

    # link/copy
    maybe_link_copy(str(base/'images'/'train'), str(out/'images'/'train'), train_imgs, symlink=args.symlink)
    maybe_link_copy(str(base/'images'/'val'),   str(out/'images'/'val'),   val_imgs,   symlink=args.symlink)

    # write filelists
    write_list(str(out/'images'/'train.txt'), train_imgs)
    write_list(str(out/'images'/'val.txt'),   val_imgs)

    # filter questions
    tr_q = filter_questions(str(base/'questions'/'CLEVR_train_questions.json'), train_imgs)
    va_q = filter_questions(str(base/'questions'/'CLEVR_val_questions.json'),   val_imgs)

    with open(out/'questions'/'CLEVR_train_questions_mini.json', 'w') as f: json.dump(tr_q, f)
    with open(out/'questions'/'CLEVR_val_questions_mini.json',   'w') as f: json.dump(va_q, f)

    print(f"Mini subset at: {out}")
    print(f"  train images: {len(train_imgs)}, train Qs: {len(tr_q['questions'])}")
    print(f"  val images:   {len(val_imgs)},   val Qs:   {len(va_q['questions'])}")

if __name__ == '__main__':
    main()
