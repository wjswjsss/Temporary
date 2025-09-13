# multivqa/data/clevr_scenes.py
import json

def load_scenes(json_path):
    with open(json_path, "r") as f:
        js = json.load(f)
    scenes = js["scenes"] if "scenes" in js else js
    # return a dict: filename -> list of GT objects
    return {s["image_filename"]: s.get("objects", []) for s in scenes}