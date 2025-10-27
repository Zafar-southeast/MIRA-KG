
from dataclasses import dataclass
from typing import List, Tuple, Dict
import json, re
import numpy as np
import pandas as pd
import torch
import torch.nn as nn


def key_ent(s: str) -> str: return s.strip()
def val_ent(r: str, o: str) -> str: return f"{r.strip()} → {o.strip()}"
def key_rel(r: str) -> str: return r.strip()
def val_rel(s: str, o: str) -> str: return f"{s.strip()} → {o.strip()}"
def key_ctx(s: str, r: str, o: str) -> str: return f"{s.strip()}, {r.strip()}, {o.strip()}"

def summarize_ctx(s: str, r: str, o: str) -> str:
    rl = r.strip().lower()
    if "was listed in" in rl:  return f"{s.strip()} was listed in {o.strip()}"
    if "was listed on" in rl:  return f"{s.strip()} was listed on {o.strip()}"
    if "was released in" in rl: return f"{s.strip()} was released in {o.strip()}"
    if "identifies location" in rl: return f"{s.strip()} identifies the location of {o.strip()}"
    if any(x in rl for x in ["headquartered in", "played home games in"]):
        return f"{s.strip()} {r.strip()} {o.strip()}"
    if any(x in rl for x in ["won", "made", "selected", "worked for", "foresaw"]):
        return f"{s.strip()} {r.strip()} {o.strip()}"
    return f"{s.strip()} {r.strip()} {o.strip()}"

def val_ctx(s: str, r: str, o: str) -> str: return summarize_ctx(s, r, o)

def parse_triple(line: str) -> Tuple[str, str, str]:
    parts = [p.strip() for p in line.split(",")]
    if len(parts) < 3:
        raise ValueError(f"Cannot parse triple: {line!r}")
    s, r, o = parts[0], parts[1], ",".join(parts[2:]).strip()
    return s, r, o


class SbertFrozenEncoder(nn.Module):
    """Frozen sentence encoder using SentenceTransformers."""
    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2", device: str = None):
        super().__init__()
        from sentence_transformers import SentenceTransformer
        self.st = SentenceTransformer(model_name)
        self.st.eval()
        for p in self.st.parameters():
            p.requires_grad_(False)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.st.to(self.device)
        with torch.no_grad():
            test = self.st.encode(["test"], convert_to_tensor=True, device=self.device)
        self.out_dim = int(test.shape[-1])

    @torch.no_grad()
    def forward(self, texts: List[str]) -> torch.Tensor:
        return self.st.encode(texts, convert_to_tensor=True, device=self.device)


@dataclass
class SlotProjections(nn.Module):
    Wk: nn.Linear
    Wv: nn.Linear
    LN_k: nn.LayerNorm
    LN_v: nn.LayerNorm

    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.Wk = nn.Linear(in_dim, out_dim, bias=True)
        self.Wv = nn.Linear(in_dim, out_dim, bias=True)
        self.LN_k = nn.LayerNorm(out_dim)
        self.LN_v = nn.LayerNorm(out_dim)

    def project_key(self, x: torch.Tensor) -> torch.Tensor:
        return self.LN_k(self.Wk(x))

    def project_val(self, x: torch.Tensor) -> torch.Tensor:
        return self.LN_v(self.Wv(x))


class HieraSlotSBERT:
    """Builds 3 slots per triple using frozen SBERT and learnable projection heads."""
    def __init__(self, sbert_name="sentence-transformers/all-MiniLM-L6-v2", d_slot: int = 256, device: str = None):
        self.encoder = SbertFrozenEncoder(sbert_name, device=device)
        self.device = self.encoder.device
        self.proj = SlotProjections(self.encoder.out_dim, d_slot).to(self.device)

    @staticmethod
    def texts_for_triple(s: str, r: str, o: str):
        return [
            ("ent", key_ent(s), val_ent(r, o)),
            ("rel", key_rel(r), val_rel(s, o)),
            ("ctx", key_ctx(s, r, o), val_ctx(s, r, o)),
        ]

    def build(self, triples: List[str]) -> Dict[str, torch.Tensor]:
        keyed = []
        for line in triples:
            s, r, o = parse_triple(line)
            keyed.extend(self.texts_for_triple(s, r, o))

        levels, key_texts, val_texts = zip(*keyed)
        key_texts = list(key_texts)
        val_texts = list(val_texts)

        with torch.no_grad():
            phi_key = self.encoder(key_texts)
            phi_val = self.encoder(val_texts)

        K = self.proj.project_key(phi_key)
        V = self.proj.project_val(phi_val)

        return {
            "levels": list(levels),
            "texts_key": key_texts,
            "texts_val": val_texts,
            "K": K,
            "V": V,
        }


def reserve_rope_positions(prefix_len: int, seq_len: int, *, base_token_pos: int = 0, prefix_offset: int = 2048):
    pos_prefix = torch.arange(prefix_offset, prefix_offset + prefix_len, dtype=torch.long)
    pos_tokens = torch.arange(base_token_pos, base_token_pos + seq_len, dtype=torch.long)
    return pos_prefix, pos_tokens
