import os
import json
from PIL import Image
from transformers import Blip2Processor, Blip2ForConditionalGeneration
import torch

# === BLIP-2 Setup ===
processor = Blip2Processor.from_pretrained("Salesforce/blip2-flan-t5-xl")
model = Blip2ForConditionalGeneration.from_pretrained(
    "Salesforce/blip2-flan-t5-xl",
    device_map="auto",
    torch_dtype=torch.float16
)

# === Paths ===
input_file = 'MMQA_test_filtered_reduced.jsonl'
output_file = 'MMQA_with_captions.jsonl'
image_folder = r'C:\Users\2023\PycharmProjects\pythia_MMQA\dataset\final_dataset_images'

# === Helper: Find image file by trying common extensions ===
def find_image_path(doc_id):
    for ext in ['.jpg', '.jpeg', '.png']:
        path = os.path.join(image_folder, f"{doc_id}{ext}")
        if os.path.exists(path):
            return path
    return None

# === Caption Generation ===
def generate_caption(image_path):
    try:
        image = Image.open(image_path).convert("RGB")
        prompt = "Describe the image in detail."
        inputs = processor(image, prompt, return_tensors="pt")
        inputs = {k: v.to(model.device) for k, v in inputs.items()}
        out = model.generate(**inputs, max_new_tokens=50)
        caption = processor.decode(out[0], skip_special_tokens=True).strip()
        return caption
    except Exception as e:
        print(f"Error generating caption for {image_path}: {e}")
        return None

# === Main Processing ===
with open(input_file, 'r', encoding='utf-8') as fin, open(output_file, 'w', encoding='utf-8') as fout:
    for line in fin:
        data = json.loads(line)

        # Track processed doc_ids to avoid duplicate captioning
        caption_cache = {}

        # Handle answers → image_instances
        for ans in data.get('answers', []):
            if ans.get('modality') == 'image':
                for inst in ans.get('image_instances', []):
                    if inst.get('doc_part') == 'image':
                        doc_id = inst.get('doc_id')
                        if doc_id not in caption_cache:
                            img_path = find_image_path(doc_id)
                            if img_path:
                                caption = generate_caption(img_path)
                                if caption:
                                    caption_cache[doc_id] = caption
                        if doc_id in caption_cache:
                            inst['image_caption'] = caption_cache[doc_id]

        # Handle supporting_context
        for ctx in data.get('supporting_context', []):
            if ctx.get('doc_part') == 'image':
                doc_id = ctx.get('doc_id')
                if doc_id not in caption_cache:
                    img_path = find_image_path(doc_id)
                    if img_path:
                        caption = generate_caption(img_path)
                        if caption:
                            caption_cache[doc_id] = caption
                if doc_id in caption_cache:
                    ctx['image_caption'] = caption_cache[doc_id]

        fout.write(json.dumps(data) + '\n')
