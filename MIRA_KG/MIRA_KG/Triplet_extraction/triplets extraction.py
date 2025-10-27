import os
import json
import time
import hashlib
from random import randint
from http import client

# === INPUT / OUTPUT PATHS ===
input_path = ""
output_txt_path = ""


user_agents = [
    "Mozilla/5.0 (Windows NT 6.1; WOW64)...",
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_7_3)..."
]

def query_gpt(prompt, model_name="gpt-4o"):
    random_agent = user_agents[randint(0, len(user_agents) - 1)]
    conn = client.HTTPSConnection("api2.aigcbest.top")

    payload = json.dumps({
        "model": model_name,
        "temperature": 0,
        "max_tokens": 4000,
        "messages": [{"role": "user", "content": prompt}]
    })

    headers = {
        'Accept': 'application/json',
        'Authorization': '',
        'User-Agent': random_agent,
        'Content-Type': 'application/json'
    }

    try:
        conn.request("POST", "/v1/chat/completions", payload, headers)
        res = conn.getresponse()
        response = res.read()
        return json.loads(response.decode('utf-8'))['choices'][0]['message']['content']
    except Exception as e:
        print(f"❌ Error during API call: {e}")
        return ""

def normalize_triplet_output(response):
    lines = response.strip().splitlines()
    triplets = []
    for line in lines:
        line = line.strip()
        if line.startswith(tuple(str(i) + "." for i in range(1, 21))):
            line = line[line.find("("):].strip()
        if line.startswith("(") and line.endswith(")"):
            triplets.append(line)
        elif " | " in line:
            parts = line.strip().split("|")
            if len(parts) == 3:
                triplets.append(f"({parts[0].strip()}, {parts[1].strip()}, {parts[2].strip()})")
    return triplets


if __name__ == '__main__':
    seen_hashes = set()
    example_count = 1

    with open(input_path, "r", encoding="utf-8") as infile, open(output_txt_path, "w", encoding="utf-8") as outfile:
        for line in infile:
            data = json.loads(line)
            question = data.get("question", "")

            texts_to_process = []

            # === Extract from answers → image_instances (image_caption) ===
            for ans in data.get("answers", []):
                if ans.get("modality") == "image":
                    for inst in ans.get("image_instances", []):
                        cap = inst.get("image_caption")
                        if cap:
                            texts_to_process.append(cap)

                # === Extract from answers → text_instances (full_text) ===
                if ans.get("modality") == "text":
                    for inst in ans.get("text_instances", []):
                        full_text = inst.get("full_text")
                        if full_text:
                            texts_to_process.append(full_text)

            # === Extract from supporting_context (image_caption + full_text) ===
            for ctx in data.get("supporting_context", []):
                cap = ctx.get("image_caption")
                if cap:
                    texts_to_process.append(cap)
                full_text = ctx.get("full_text") or ctx.get("text")  # sometimes it's "text"
                if full_text:
                    texts_to_process.append(full_text)

            # === Send each piece of text for triplet generation ===
            for text in texts_to_process:
                combined = (question + text).strip()
                hash_key = hashlib.md5(combined.encode()).hexdigest()
                if hash_key in seen_hashes:
                    continue
                seen_hashes.add(hash_key)

                prompt = f"""Extract knowledge triplets from the following text. Each triplet should be in the format:
(subject, relation, object)

Question: {question}

Text:
\"{text}\"

Triplets:"""

                print(f"▶ Prompt {example_count}... sending to GPT-4o")
                response = query_gpt(prompt)
                triplets = normalize_triplet_output(response)

                if triplets:
                    outfile.writelines(t + "\n" for t in triplets)
                else:
                    outfile.write("(No triplets found)\n")

                example_count += 1
                time.sleep(1)  # Respect rate limits


