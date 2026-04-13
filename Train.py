# ─────────────────────────────────────────────
# FINAL PRODUCTION FAKE NEWS MODEL (UPGRADED)
# ─────────────────────────────────────────────

import re, random, json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.utils.data import Dataset, DataLoader

from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, f1_score, roc_auc_score, confusion_matrix
from sklearn.utils.class_weight import compute_class_weight

from transformers import AutoModel, AutoTokenizer, get_cosine_schedule_with_warmup, DataCollatorWithPadding
from tqdm.auto import tqdm


# ── CONFIG ───────────────────────────────────
@dataclass
class CFG:
    checkpoint = "distilroberta-base"
    max_len = 256
    batch_size = 32
    epochs = 3

    lr = 2e-5
    weight_decay = 0.01
    warmup_frac = 0.1

    dropout = 0.3
    seed = 42
    output_dir = "final_model_v2"


cfg = CFG()


# ── SETUP ────────────────────────────────────
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

set_seed(cfg.seed)
torch.backends.cudnn.benchmark = True

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device)

OUT = Path(cfg.output_dir)
OUT.mkdir(exist_ok=True)


# ── CLEANING ─────────────────────────────────
_URL = re.compile(r"https?://\S+|www\.\S+")
_HTML = re.compile(r"<.*?>")
_MULTI = re.compile(r"\s+")

def clean_text(text):
    text = str(text).lower()
    text = _URL.sub(" ", text)
    text = _HTML.sub(" ", text)
    text = _MULTI.sub(" ", text)
    return text.strip()


# ── LOAD DATASETS ────────────────────────────
def load_all_datasets():
    dfs = []

    # ISOT
    fake = pd.read_csv("../data/ISOT/Fake.csv")
    real = pd.read_csv("../data/ISOT/True.csv")
    fake["label"] = 1
    real["label"] = 0
    isot = pd.concat([fake, real])
    isot["text"] = isot["title"].fillna("") + " " + isot["text"].fillna("")
    dfs.append(isot[["text", "label"]])

    # FakeNewsNet
    bf_fake = pd.read_csv("../data/FakeNewsNet/BuzzFeed_fake_news_content.csv")
    bf_real = pd.read_csv("../data/FakeNewsNet/BuzzFeed_real_news_content.csv")
    pf_fake = pd.read_csv("../data/FakeNewsNet/PolitiFact_fake_news_content.csv")
    pf_real = pd.read_csv("../data/FakeNewsNet/PolitiFact_real_news_content.csv")

    bf_fake["label"] = 1
    bf_real["label"] = 0
    pf_fake["label"] = 1
    pf_real["label"] = 0

    fnn = pd.concat([bf_fake, bf_real, pf_fake, pf_real])
    fnn["text"] = fnn["title"].fillna("") + " " + fnn["text"].fillna("")
    dfs.append(fnn[["text", "label"]])

    # COVID
    covid_fake = pd.read_csv("../data/COVID/NewsFakeCOVID-19.csv")
    covid_real = pd.read_csv("../data/COVID/NewsRealCOVID-19.csv")

    covid_fake["label"] = 1
    covid_real["label"] = 0
    covid = pd.concat([covid_fake, covid_real])

    if "text" in covid.columns:
        covid["text"] = covid["text"]
    elif "content" in covid.columns:
        covid["text"] = covid["content"]

    dfs.append(covid[["text", "label"]])

    # LIAR
    liar = pd.read_csv("../data/LIAR/train.tsv", sep="\t", header=None)
    liar = liar[[1, 2]]
    liar.columns = ["label", "text"]

    fake_labels = ["false", "barely-true", "pants-fire"]
    liar["label"] = liar["label"].apply(lambda x: 1 if x in fake_labels else 0)

    dfs.append(liar)

    df = pd.concat(dfs, ignore_index=True)
    return df


df = load_all_datasets()
df["text"] = df["text"].apply(clean_text)
df = df.dropna().drop_duplicates("text")
df = df[df["text"].str.len() > 30]

print("Dataset size:", len(df))


# ── SPLIT ────────────────────────────────────
train_df, temp_df = train_test_split(df, test_size=0.2, stratify=df["label"], random_state=42)
val_df, test_df = train_test_split(temp_df, test_size=0.5, stratify=temp_df["label"], random_state=42)


# ── TOKENIZER ────────────────────────────────
tokenizer = AutoTokenizer.from_pretrained(cfg.checkpoint)

def tokenize(texts):
    return tokenizer(texts, truncation=True, max_length=cfg.max_len)

train_enc = tokenize(train_df.text.tolist())
val_enc   = tokenize(val_df.text.tolist())
test_enc  = tokenize(test_df.text.tolist())


# ── DATASET ──────────────────────────────────
class DatasetFN(Dataset):
    def __init__(self, encodings, labels):
        self.encodings = encodings
        self.labels = labels.tolist()

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        item = {k: torch.tensor(v[i]) for k, v in self.encodings.items()}
        item["labels"] = torch.tensor(self.labels[i])
        return item


collator = DataCollatorWithPadding(tokenizer)

train_loader = DataLoader(DatasetFN(train_enc, train_df.label), batch_size=cfg.batch_size, shuffle=True, collate_fn=collator)
val_loader   = DataLoader(DatasetFN(val_enc, val_df.label), batch_size=cfg.batch_size*2, collate_fn=collator)
test_loader  = DataLoader(DatasetFN(test_enc, test_df.label), batch_size=cfg.batch_size*2, collate_fn=collator)


# ── MODEL ────────────────────────────────────
class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = AutoModel.from_pretrained(cfg.checkpoint, use_safetensors=True)
        hidden = self.model.config.hidden_size

        self.head = nn.Sequential(
            nn.Dropout(cfg.dropout),
            nn.Linear(hidden, 256),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(256, 2)
        )

    def forward(self, input_ids, attention_mask):
        x = self.model(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state[:, 0]
        return self.head(x)


model = Model().to(device)


# ── LOSS (IMPROVED) ──────────────────────────
weights = compute_class_weight("balanced", classes=np.unique(train_df.label), y=train_df.label)
weights = torch.tensor(weights, dtype=torch.float32).to(device)

loss_fn = nn.CrossEntropyLoss(weight=weights)


# ── OPTIMIZER ────────────────────────────────
optimizer = AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)

steps = len(train_loader) * cfg.epochs
scheduler = get_cosine_schedule_with_warmup(
    optimizer,
    int(cfg.warmup_frac * steps),
    steps
)

scaler = torch.amp.GradScaler("cuda")


# ── TRAINING ─────────────────────────────────
best_f1 = 0

for epoch in range(cfg.epochs):
    model.train()
    total_loss = 0

    for batch in tqdm(train_loader):
        batch = {k: v.to(device) for k, v in batch.items()}

        optimizer.zero_grad(set_to_none=True)

        with torch.amp.autocast("cuda"):
            logits = model(batch["input_ids"], batch["attention_mask"])
            loss = loss_fn(logits, batch["labels"])

        scaler.scale(loss).backward()

        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)

        scaler.step(optimizer)
        scaler.update()
        scheduler.step()

        total_loss += loss.item()

    avg_loss = total_loss / len(train_loader)

    # VALIDATION
    model.eval()
    preds, labs = [], []

    with torch.no_grad():
        for batch in val_loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            logits = model(batch["input_ids"], batch["attention_mask"])

            preds += logits.argmax(-1).cpu().tolist()
            labs += batch["labels"].cpu().tolist()

    f1 = f1_score(labs, preds, average="macro")
    print(f"Epoch {epoch+1} | Loss {avg_loss:.4f} | F1 {f1:.4f}")

    if f1 > best_f1:
        best_f1 = f1
        torch.save(model.state_dict(), OUT/"best.pt")


# ── TEST + SAVE ──────────────────────────────
model.load_state_dict(torch.load(OUT/"best.pt", weights_only=True))
model.eval()

preds, labs, probs = [], [], []

with torch.no_grad():
    for batch in test_loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        logits = model(batch["input_ids"], batch["attention_mask"])
        p = torch.softmax(logits, -1)

        preds += logits.argmax(-1).cpu().tolist()
        probs += p[:,1].cpu().tolist()
        labs += batch["labels"].cpu().tolist()


# SAVE EVERYTHING
with open(OUT/"classification_report.json", "w") as f:
    json.dump(classification_report(labs, preds, output_dict=True), f, indent=2)

np.save(OUT/"confusion_matrix.npy", confusion_matrix(labs, preds))

pd.DataFrame({"true": labs, "pred": preds, "prob": probs}).to_csv(OUT/"predictions.csv", index=False)

with open(OUT/"metrics.json", "w") as f:
    json.dump({
        "f1": f1_score(labs, preds),
        "accuracy": float((np.array(labs)==np.array(preds)).mean()),
        "roc_auc": roc_auc_score(labs, probs)
    }, f, indent=2)

tokenizer.save_pretrained(OUT)

with open(OUT/"config.json", "w") as f:
    json.dump(cfg.__dict__, f, indent=2)

print("🔥 FINAL MODEL READY:", OUT)