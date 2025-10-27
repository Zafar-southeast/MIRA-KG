import torch
import torch.nn as nn
from transformers import Blip2Processor, Blip2VisionModel
from sentence_transformers import SentenceTransformer
from PIL import Image

class MultimodalFusion(nn.Module):
    def __init__(self, sbert_name="sentence-transformers/all-MiniLM-L6-v2",
                 blip_name="Salesforce/blip2-flan-t5-xl", d_out=256):
        super().__init__()

        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        # ----- Text encoder (frozen SBERT) -----
        self.text_encoder = SentenceTransformer(sbert_name, device=self.device)
        self.text_encoder.eval()
        for p in self.text_encoder.parameters():
            p.requires_grad_(False)
        self.d_in_text = self.text_encoder.get_sentence_embedding_dimension()

        # ----- Image encoder (frozen BLIP-2 Vision) -----
        self.blip_proc = Blip2Processor.from_pretrained(blip_name)
        self.blip_model = Blip2VisionModel.from_pretrained(blip_name).to(self.device)
        self.blip_model.eval()
        for p in self.blip_model.parameters():
            p.requires_grad_(False)
        self.d_in_img = self.blip_model.config.hidden_size

        # ----- Shared projection heads + LayerNorm -----
        self.W_t = nn.Linear(self.d_in_text, d_out, bias=True).to(self.device)
        self.W_v = nn.Linear(self.d_in_img, d_out, bias=True).to(self.device)
        self.ln_t = nn.LayerNorm(d_out).to(self.device)
        self.ln_v = nn.LayerNorm(d_out).to(self.device)
        self.b_fv = nn.Parameter(torch.zeros(d_out, device=self.device))
        self.d_out = d_out

     @torch.no_grad()
    def encode_text(self, text: str) -> torch.Tensor:
        # SBERT often outputs CPU tensors, so move them explicitly
        vec = self.text_encoder.encode([text], convert_to_tensor=True)
        return vec.to(self.device)

    @torch.no_grad()
    def encode_image(self, image: Image.Image) -> torch.Tensor:
        inputs = self.blip_proc(images=image, return_tensors="pt").to(self.device)
        out = self.blip_model(**inputs)
        feats = out.pooler_output if hasattr(out, "pooler_output") else out.last_hidden_state.mean(dim=1)
        feats = feats.squeeze(0)
        feats = feats / feats.norm(dim=-1, keepdim=True)
        return feats.to(self.device)

    def forward(self, text: str, image: Image.Image = None, text_fallback: str = None) -> torch.Tensor:
        device = self.device

        # --- Text embedding ---
        E_text = self.encode_text(text).to(device)

        # --- Image embedding or fallback text ---
        if image is not None:
            E_img = self.encode_image(image).to(device)
            E_v_hat = self.ln_v(self.W_v(E_img))
        elif text_fallback:
            # use text projection when image is missing
            E_img = self.encode_text(text_fallback).to(device)
            E_v_hat = self.ln_t(self.W_t(E_img))
        else:
            # no image or fallback -> zero vector in image space
            E_img = torch.zeros((1, self.d_in_img), device=device)
            E_v_hat = self.ln_v(self.W_v(E_img))

        # --- Eq. (10): Project and fuse ---
        E_t_hat = self.ln_t(self.W_t(E_text))
        E_fusion = E_t_hat + E_v_hat + self.b_fv
        return E_fusion
