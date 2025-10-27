import json, os, torch
from PIL import Image
from tqdm import tqdm
from huggingface_hub import login

from fusion import MultimodalFusion
from hieraslot_sbert import HieraSlotSBERT
from gating_and_process import CrossModalGate, compute_structural_prior, load_image_by_id
from generation import KGJSAGenerator

# ------------------------- CONFIG -------------------------
JSON_PATH = r""
IMG_DIR = r""
OUTPUT_JSON = ""




def process_entry(entry, fusion, hiera, generator, device):
    question = entry.get("question", "")
    subgraph = entry.get("subgraph", [])
    full_text = entry.get("full_text", "")
    image_id = entry.get("image_id", None)
    original_answer = entry.get("answer", "[No original answer in dataset]")

    # ---------- Fusion ----------
    if image_id:
        image = load_image_by_id(image_id, IMG_DIR)
        E_fusion = fusion(question, image=image, text_fallback=full_text)
    else:
        E_fusion = fusion(question, image=None, text_fallback=full_text)

    # ---------- HieraSlot ----------
    out = hiera.build(subgraph)
    levels = out["levels"]
    sp = torch.tensor(compute_structural_prior(subgraph, levels), device=device)

    # ---------- Gating ----------
    gate = CrossModalGate(256).to(device)
    g = gate(E_fusion.to(device), E_fusion.to(device), sp)
    keep = (g > gate.eps)

    # ---------- KG-JSA Generation ----------
    answer = generator.generate_with_slots(
        question=question,
        hiera_out=out,
        gate_scores=g.detach().cpu(),
        keep_mask=keep.detach().cpu(),
        fused_context_hint=full_text,
        max_new_tokens=256,
        temperature=0.2,
        top_p=0.95,
        do_sample=True,
    )

    return {
        "question": question.strip(),
        "generated_answer": answer.strip(),
        "original_answer": original_answer.strip(),
    }


# ----------------------------------------------------------
def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"

    with open(JSON_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)

    print(f"Loaded {len(data)} entries from dataset.")

    # Initialize shared components
    fusion = MultimodalFusion(d_out=256)
    hiera = HieraSlotSBERT(d_slot=256)
    generator = KGJSAGenerator()

    results = []
    for i, entry in enumerate(tqdm(data, desc="Processing entries")):
        try:
            result = process_entry(entry, fusion, hiera, generator, device)
            results.append(result)
        except Exception as e:
            print(f"[Warning] Failed on entry {i}: {e}")
            continue

    # Save all results
    with open(OUTPUT_JSON, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

   
if __name__ == "__main__":
    main()
