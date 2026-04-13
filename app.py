import re
from flask import Flask, render_template, request
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import RobertaTokenizerFast, RobertaModel

app = Flask(__name__)

class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = RobertaModel.from_pretrained("distilroberta-base")
        h = self.model.config.hidden_size
        self.head = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(h, 256),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(256, 2)
        )

    def forward(self, ids, mask):
        x = self.model(ids, attention_mask=mask).last_hidden_state[:, 0]
        return self.head(x)

# Safely setup device (fallback to CPU securely to avoid MPS load errors)
if torch.backends.mps.is_available():
    device = torch.device("mps")
elif torch.cuda.is_available():
    device = torch.device("cuda")
else:
    device = torch.device("cpu")

# Load model cleanly 
model = Model()
model.load_state_dict(torch.load("best.pt", map_location="cpu", weights_only=True))
model.to(device)
model.eval()

tokenizer = RobertaTokenizerFast.from_pretrained("distilroberta-base")
max_len = 256

def predict(text):
    # Precise dataset cleaning
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"\s+", " ", text).strip()[:512]

    enc = tokenizer(
        text,
        max_length=max_len,
        padding="max_length",
        truncation=True,
        return_tensors="pt"
    )

    ids = enc["input_ids"].to(device)
    mask = enc["attention_mask"].to(device)

    with torch.no_grad():
        logits = model(ids, mask)
        probs = F.softmax(logits, dim=-1)

        pred = torch.argmax(probs, dim=1).item()
        confidence = torch.max(probs).item()

    confidence_pct = confidence * 100

    # Inconclusive fallback threshold
    if confidence_pct < 70.0:
        return {
            "status": "Inconclusive / Mixed",
            "icon": "⚠️",
            "class": "unsure",
            "confidence": f"{confidence_pct:.1f}%"
        }

    # Based on user override: 0 = Truth/Real, 1 = Fake
    is_real = pred == 0
    return {
        "status": "Authentic News" if is_real else "Likely Fake News",
        "icon": "✅" if is_real else "🚨",
        "class": "real" if is_real else "fake",
        "confidence": f"{confidence_pct:.1f}%"
    }


@app.route("/", methods=["GET", "POST"])
def home():
    prediction = None
    news_text = ""

    if request.method == "POST":
        news_text = request.form.get("news", "")
        if news_text.strip():
            prediction = predict(news_text)

    return render_template("index.html", prediction=prediction, text=news_text)


if __name__ == "__main__":
    app.run(debug=True,port =5001)
