import torch
from transformers import BertTokenizer, BertForSequenceClassification

MODEL_DIR = "models/bert_fake_news"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

tokenizer = BertTokenizer.from_pretrained(MODEL_DIR)
model = BertForSequenceClassification.from_pretrained(MODEL_DIR).to(DEVICE)
model.eval()


def predict_news(text: str):
    
    if not isinstance(text, str) or len(text.strip()) == 0:
        raise ValueError("Input text must be a non-empty string")

    if len(text.split()) < 50:
        raise ValueError("Please enter a full news article (minimum 50 words).")

    
    encoding = tokenizer(
        text,
        truncation=True,
        padding="max_length",
        max_length=128,
        return_tensors="pt"
    )

    input_ids = encoding["input_ids"].to(DEVICE)
    attention_mask = encoding["attention_mask"].to(DEVICE)

    
    with torch.no_grad():
        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask
        )

        probs = torch.softmax(outputs.logits, dim=1)
        sorted_probs, _ = torch.sort(probs, descending=True)
        confidence_gap = sorted_probs[0][0] - sorted_probs[0][1].item()

        confidence, prediction = torch.max(probs, dim=1)


    confidence_pct = confidence.item() * 100

    
    if confidence_pct < 85 or confidence_gap<0.20:
        label = "UNCERTAIN"
    else:
        label = model.config.id2label[prediction.item()]

    return {
        "label": label,
        "confidence": round(confidence_pct, 2)
    }
