
import os, json, glob
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from hieraslot_sbert import HieraSlotSBERT, SbertFrozenEncoder, reserve_rope_positions, parse_triple

# ------------------------- PATHS -------------------------
JSON_PATH = r""
IMAGES_DIR = r""
OUTPUT_DIR = ""
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ------------------------- Visual & Gate Components ------------------------

class FrozenCLIPImageEncoder(nn.Module):
    """Frozen CLIP image encoder."""
    def __init__(self, model_name: str = "openai/clip-vit-base-patch32", device: str = None):
        super().__init__()
        from transformers import CLIPModel, CLIPProcessor
        self.model = CLIPModel.from_pretrained(model_name)
        self.proc = CLIPProcessor.from_pretrained(model_name)
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)
        with torch.no_grad():
            dummy = Image.new("RGB", (224, 224))
            inputs = self.proc(images=dummy, return_tensors="pt").to(self.device)
            feats = self.model.get_image_features(**inputs)
        self.out_dim = int(feats.shape[-1])

    @torch.no_grad()
    def forward(self, pil: Image.Image) -> torch.Tensor:
        x = self.proc(images=pil, return_tensors="pt").to(self.device)
        f = self.model.get_image_features(**x)
        f = f.squeeze(0)
        return f / (f.norm() + 1e-8)


class VisualAdapter(nn.Module):
    def __init__(self, in_dim, d):
        super().__init__()
        self.ln = nn.LayerNorm(d)
        self.fc = nn.Linear(in_dim, d)

    def forward(self, x):
        return self.ln(self.fc(x))


class TextAdapter(nn.Module):
    def __init__(self, in_dim, d):
        super().__init__()
        self.ln = nn.LayerNorm(d)
        self.fc = nn.Linear(in_dim, d)

    def forward(self, x):
        return self.ln(self.fc(x))


class CrossModalGate(nn.Module):
    """Implements scalar gate g_t ∈ [0,1] from h_t, v_t, s_p."""
    def __init__(self, d, eps=0.6):
        super().__init__()
        self.w_q = nn.Parameter(torch.zeros(d))
        self.w_v = nn.Parameter(torch.zeros(d))
        self.w_s = nn.Parameter(torch.tensor(1.0))
        self.b_g = nn.Parameter(torch.tensor(0.0))
        self.eps = eps

    def forward(self, h_t, v_t, s_p):
        # flatten if batch-like
        if h_t.dim() > 1:
            h_t = h_t.view(-1)
        if v_t.dim() > 1:
            v_t = v_t.view(-1)
        # compute scalar gate
        logits = torch.dot(self.w_q, h_t) + torch.dot(self.w_v, v_t) + self.w_s * s_p + self.b_g
        g_t = torch.sigmoid(logits)
        # ensure minimal gate (avoid zero-out)
        g_t = (1 - self.eps) * g_t + self.eps * 0.5
        return g_t



def compute_structural_prior(triples, levels):
    """Compute a normalized degree-based structural prior s_p per slot."""
    deg = {}
    parsed = [parse_triple(t) for t in triples]
    for s, r, o in parsed:
        for x in (s, r, o):
            deg[x] = deg.get(x, 0) + 1
    maxd = max(deg.values()) or 1
    sp = []
    for s, r, o in parsed:
        for lvl in ("ent", "rel", "ctx"):
            node = s if lvl in ("ent", "ctx") else r
            sp.append(deg.get(node, 0) / maxd)
    assert len(sp) == len(levels)
    return sp


def load_image_by_id(img_id, base):
    for ext in [".jpg", ".jpeg", ".png", ".webp"]:
        path = os.path.join(base, img_id + ext)
        if os.path.exists(path):
            return Image.open(path).convert("RGB")
    g = glob.glob(os.path.join(base, img_id + ".*"))
    if g:
        return Image.open(g[0]).convert("RGB")
    return None
