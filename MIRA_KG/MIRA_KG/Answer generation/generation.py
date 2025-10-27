
from typing import List, Dict, Optional
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

DEFAULT_MODEL = "meta-llama/Llama-3.2-11B-Vision-Instruct"

class KGJSAGenerator:
    def __init__(
        self,
        model_name: str = DEFAULT_MODEL,
        device: Optional[str] = None,
        dtype: Optional[torch.dtype] = None,
    ):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        if dtype is None:
            dtype = torch.bfloat16 if self.device == "cuda" else torch.float32

        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name, use_fast=True, trust_remote_code=True
        )
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name, torch_dtype=dtype, trust_remote_code=True
        ).to(self.device)
        self.model.eval()

    @staticmethod
    def _format_prefix_memories(
        levels: List[str],
        keys: List[str],
        vals: List[str],
        gate_scores: torch.Tensor,
        keep_mask: torch.Tensor,
        top_k: int = 16,
    ) -> str:
        kept_idx = torch.nonzero(keep_mask, as_tuple=True)[0]
        if kept_idx.numel() == 0:
            return "None."

        scores = gate_scores[kept_idx]
        order = torch.argsort(scores, descending=True)
        kept_ordered = kept_idx[order].tolist()

        lines = []
        for i in kept_ordered[:top_k]:
            tag = levels[i]
            k = keys[i]
            v = vals[i]
            g = float(gate_scores[i].item())
            lines.append(f"[{tag}] {k} → {v}  (gate={g:.3f})")
        return "\n".join(lines)

     def generate_with_slots(
        self,
        question: str,
        hiera_out: Dict[str, torch.Tensor],
        gate_scores: torch.Tensor,
        keep_mask: torch.Tensor,
        fused_context_hint: Optional[str] = None,
        max_new_tokens: int = 256,
        temperature: float = 0.2,
        top_p: float = 0.95,
        do_sample: bool = True,
    ) -> str:
        prefix_block = self._format_prefix_memories(
            hiera_out["levels"],
            hiera_out["texts_key"],
            hiera_out["texts_val"],
            gate_scores,
            keep_mask,
        )

        fused_hint = (f"\n\nFused multimodal hint:\n{fused_context_hint.strip()}"
                      if fused_context_hint else "")
        system_msg = (
            "You are a multimodal reasoning model using Knowledge-Guided Joint Self-Attention (KG-JSA).\n"
            "You are given fused multimodal knowledge as prefix memories. "
            "Use them to reason carefully and respond precisely.\n\n"
            "Format your final response exactly as:\n"
            "Answer is: <your short, factual answer here>\n\n"
            f"Prefix memories (ranked by gating):\n{prefix_block}{fused_hint}"
        )

        messages = [
            {"role": "system", "content": system_msg},
            {"role": "user", "content": f"Question: {question}\n\nAnswer is:"},
        ]

        input_ids = self.tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=True,
            return_tensors="pt"
        ).to(self.device)

        with torch.no_grad():
            outputs = self.model.generate(
                input_ids=input_ids,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
                do_sample=do_sample,
                pad_token_id=self.tokenizer.eos_token_id,
            )

        gen_ids = outputs[0, input_ids.shape[-1]:]
        text = self.tokenizer.decode(gen_ids, skip_special_tokens=True)

        # Ensure it ends with "Answer is:" marker
        if not text.strip().lower().startswith("answer"):
            text = "Answer is: " + text.strip()
        elif not text.strip().lower().endswith(":"):
            text = text.strip() + "\n\nAnswer is:"

        return text.strip()
