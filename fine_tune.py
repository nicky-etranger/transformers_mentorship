import argparse
from pathlib import Path

import torch
from sklearn.metrics import accuracy_score, f1_score
from torch.optim import AdamW
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSequenceClassification, DataCollatorWithPadding, set_seed

from data import DATA_PATH, LABELS, SEED, load_dataset, split_dataset
from embeddings import choose_device
from tokenization import MAX_LENGTH, MODEL_NAME, load_tokenizer


MODEL_DIR = Path("artifacts/fine_tuned_model")
TRAINING_REPORT = Path("reports/fine_tuned_results.txt")


class SentimentDataset(Dataset):
    def __init__(self, frame, tokenizer):
        self.encodings = tokenizer(frame["text"].tolist(), truncation=True, max_length=MAX_LENGTH)
        self.labels = frame["label"].tolist()

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        item = {key: values[index] for key, values in self.encodings.items()}
        item["labels"] = self.labels[index]
        return item


def train_epoch(model, dataloader, optimizer, device):
    model.train()
    total_loss = 0.0
    for batch in dataloader:
        batch = batch.to(device)
        optimizer.zero_grad()
        loss = model(**batch).loss
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * len(batch["labels"])
    return total_loss / len(dataloader.dataset)


@torch.no_grad()
def evaluate(model, dataloader, device):
    model.eval()
    predictions = []
    labels = []
    for batch in dataloader:
        labels.extend(batch.pop("labels").tolist())
        logits = model(**batch.to(device)).logits
        predictions.extend(logits.argmax(dim=-1).cpu().tolist())
    return accuracy_score(labels, predictions), f1_score(labels, predictions, average="macro")


def main():
    parser = argparse.ArgumentParser(description="Fine-tune DistilBERT for SST-2.")
    parser.add_argument("--data", type=Path, default=DATA_PATH)
    parser.add_argument("--epochs", type=int, default=3, choices=(3, 4, 5))
    args = parser.parse_args()

    set_seed(SEED)
    train_pool, _ = split_dataset(load_dataset(args.data))
    train, validation = split_dataset(train_pool)
    tokenizer = load_tokenizer()
    collator = DataCollatorWithPadding(tokenizer, pad_to_multiple_of=8)
    train_loader = DataLoader(
        SentimentDataset(train, tokenizer), batch_size=16, shuffle=True, collate_fn=collator,
    )
    validation_loader = DataLoader(
        SentimentDataset(validation, tokenizer), batch_size=16, collate_fn=collator,
    )

    device = choose_device()
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=len(LABELS),
        id2label=LABELS,
        label2id={value: key for key, value in LABELS.items()},
    ).to(device)
    optimizer = AdamW(model.parameters(), lr=2e-5)

    rows = [f"Fine-tuning ({len(train)} training, {len(validation)} validation texts)"]
    print(f"{rows[0]} on {device}", flush=True)
    for epoch in range(1, args.epochs + 1):
        loss = train_epoch(model, train_loader, optimizer, device)
        accuracy, macro_f1 = evaluate(model, validation_loader, device)
        row = (
            f"Epoch {epoch}/{args.epochs} | Train loss: {loss:.4f} | "
            f"Validation accuracy: {accuracy:.4f} | Validation macro F1: {macro_f1:.4f}"
        )
        rows.append(row)
        print(row, flush=True)

    model.save_pretrained(MODEL_DIR)
    tokenizer.save_pretrained(MODEL_DIR)
    TRAINING_REPORT.parent.mkdir(parents=True, exist_ok=True)
    TRAINING_REPORT.write_text("\n".join(rows) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
