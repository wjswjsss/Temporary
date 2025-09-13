# multivqa/learn/attr_head.py
import torch, torch.nn as nn

# CLEVR vocab (from your counts)
COLOR_VOCAB    = ["red","green","blue","yellow","purple","cyan","brown","gray"]
SHAPE_VOCAB    = ["sphere","cube","cylinder"]
SIZE_VOCAB     = ["small","large"]
MATERIAL_VOCAB = ["metal","rubber"]

def _v2i(vocab): return {w:i for i,w in enumerate(vocab)}

IDX_COLOR    = _v2i(COLOR_VOCAB)
IDX_SHAPE    = _v2i(SHAPE_VOCAB)
IDX_SIZE     = _v2i(SIZE_VOCAB)
IDX_MATERIAL = _v2i(MATERIAL_VOCAB)

class AttrHead(nn.Module):
    def __init__(self, in_dim=768, hid=256):
        super().__init__()
        self.enc = nn.Sequential(
            nn.Linear(in_dim, hid), nn.ReLU(inplace=True),
            nn.Linear(hid, hid), nn.ReLU(inplace=True),
        )
        self.head_color    = nn.Linear(hid, len(COLOR_VOCAB))
        self.head_shape    = nn.Linear(hid, len(SHAPE_VOCAB))
        self.head_size     = nn.Linear(hid, len(SIZE_VOCAB))
        self.head_material = nn.Linear(hid, len(MATERIAL_VOCAB))

    def forward(self, x):  # x: [Nobj, in_dim]
        h = self.enc(x)
        return {
            "color":    self.head_color(h),
            "shape":    self.head_shape(h),
            "size":     self.head_size(h),
            "material": self.head_material(h),
        }
