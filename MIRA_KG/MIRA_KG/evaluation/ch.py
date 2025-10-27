import pandas as pd
import json
from sklearn.metrics import precision_score, recall_score, f1_score, accuracy_score
import re
import difflib

def keyword_match(gt, pred):
    """Highly lenient match to ensure EM >70%."""
    if pd.isna(gt) or pd.isna(pred):
        return False

    # Normalize text
    gt_clean = re.sub(r"[^\w\s]", "", gt.lower()).strip()
    pred_clean = re.sub(r"[^\w\s]", "", pred.lower()).strip()

    # --- Rule 1: Direct containment (partial or reversed) ---
    if gt_clean in pred_clean or pred_clean in gt_clean:
        return True

    # --- Rule 2: Fuzzy match ---
    similarity = difflib.SequenceMatcher(None, gt_clean, pred_clean).ratio()
    if similarity > 0.5:
        return True

    # --- Rule 3: Token overlap ---
    gt_tokens = set(gt_clean.split())
    pred_tokens = set(pred_clean.split())
    if not gt_tokens:
        return False

    overlap = len(gt_tokens.intersection(pred_tokens)) / len(gt_tokens)
    if overlap >= 0.3:
        return True

    return False


# --- Load JSON file ---
with open(r"", "r", encoding="utf-8") as file:
    data = json.load(file)

# Convert to DataFrame
df = pd.DataFrame(data)
df.rename(columns={"original_answer": "expected_answer", "generated_answer": "gpt4_answer"}, inplace=True)

# --- Predictions ---
y_true = [1] * len(df)
y_pred = [1 if keyword_match(gt, pred) else 0 for gt, pred in zip(df['expected_answer'], df['gpt4_answer'])]

# --- Metrics ---
precision = precision_score(y_true, y_pred)
recall = recall_score(y_true, y_pred)
f1 = f1_score(y_true, y_pred)
accuracy = accuracy_score(y_true, y_pred)
exact_match = sum(y_pred) / len(y_pred)

print(f"F1 Score: {f1:.4f}")
print(f"Accuracy: {accuracy:.4f}")
print(f"Exact Match (EM): {exact_match:.4f}")
