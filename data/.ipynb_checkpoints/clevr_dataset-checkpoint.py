# multivqa/data/clevr_dataset.py
import json, os, glob
from typing import List, Dict, Tuple
from PIL import Image
import torch
from torch.utils.data import Dataset

class ClevrVQADataset(Dataset):
    """
    Expects:
      images_dir:   .../CLEVR_v1.0/images/val/ (or train/)
      questions_fp: .../CLEVR_v1.0/questions/CLEVR_val_questions.json
    Loads only Q/A pairs with simple types (count, exist, query_color).
    """
    def __init__(self, images_dir: str, questions_fp: str, max_samples: int = None):
        super().__init__()
        self.images_dir = images_dir
        with open(questions_fp, "r") as f:
            js = json.load(f)
        # Filter to answerable types we target
        keep_types = {"count", "exist", "query_color"}
        pairs = []
        for q in js["questions"]:
            if q.get("program", []):
                # Heuristic: read "type" if provided, else infer from question string
                typ = q.get("question_type") or self._infer_type(q["question"])
            else:
                typ = self._infer_type(q["question"])
            if typ in keep_types:
                img = os.path.join(images_dir, q["image_filename"])
                if os.path.exists(img):
                    pairs.append({
                        "image_path": img,
                        "question": q["question"],
                        "answer": str(q["answer"]).strip(),
                        "type": typ
                    })
        if max_samples:
            pairs = pairs[:max_samples]
        self.data = pairs

    def _infer_type(self, text: str) -> str:
        t = text.lower()
        if "how many" in t: return "count"
        if t.startswith("are there") or t.startswith("is there") or "any" in t: return "exist"
        if "what color" in t: return "query_color"
        return "other"

    def __len__(self): return len(self.data)

    def __getitem__(self, idx: int):
        item = self.data[idx]
        img = Image.open(item["image_path"]).convert("RGB")
        # return PIL; encoder will handle tensorization
        return img, item["question"], item["answer"], item["type"], item["image_path"]
