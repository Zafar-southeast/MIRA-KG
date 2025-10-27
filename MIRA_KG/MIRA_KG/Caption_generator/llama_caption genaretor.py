import os
import json
from PIL import Image
import torch
from transformers import MllamaForConditionalGeneration, AutoProcessor
from huggingface_hub import login



model_id = "meta-llama/Llama-3.2-11B-Vision-Instruct"
model = MllamaForConditionalGeneration.from_pretrained(
    model_id,
    torch_dtype=torch.bfloat16,  # Use torch.float16 if necessary
    device_map="auto"
)
processor = AutoProcessor.from_pretrained(model_id)

# === Paths ===
input_file = ''
output_file = ''
image_folder = ''

# === Helper: Find image file by trying common extensions ===
def find_image_path(doc_id):
    for ext in ['.jpg', '.jpeg', '.png']:
        path = os.path.join(image_folder, f"{doc_id}{ext}")
        if os.path.exists(path):
            return path
    return None
 
def generate_caption(image_path):
    try:
        image = Image.open(image_path).convert("RGB")

        messages = [
            {"role": "user", "content": [
                {"type": "image"},
                {"type": "text", "text": "Generate a detailed caption for this image."}
            ]}
        ]
        prompt = processor.apply_chat_template(messages, add_generation_prompt=True)
        inputs = processor(image, prompt, return_tensors="pt").to(model.device)

        with torch.no_grad():
            output = model.generate(**inputs, max_new_tokens=50)

        caption = processor.decode(output[0], skip_special_tokens=True).strip()
        return caption
    except Exception as e:
        print(f"Error generating caption for {image_path}: {e}")
        return None


with open(input_file, 'r', encoding='utf-8') as fin, open(output_file, 'w', encoding='utf-8') as fout:
    for line in fin:
        data = json.loads(line)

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
