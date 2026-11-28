import argparse
from pathlib import Path

import joblib
import torch
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    f1_score,
)
from transformers import AutoModelForSequenceClassification

from baseline import BASELINE_PATH
from data import DATA_PATH, LABELS, load_dataset, split_dataset
from embeddings import choose_device, get_embeddings, load_encoder
from fine_tune import MODEL_DIR as FINE_TUNED_DIR
from tokenization import load_tokenizer, tokenize_texts

PREDICTIONS_PATH = Path("artifacts/test_predictions.csv")
REPORT_DIR = Path("reports")
EXAMPLES = [
    "This movie was absolutely fantastic!",
    "Terrible, waste of my time.",
    "It was okay, nothing special.",
    "Best film I've seen this year!",
    "Boring and too long.",
]


def load_fine_tuned(model_dir=FINE_TUNED_DIR):
    tokenizer = load_tokenizer(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir)
    return model.to(choose_device()).eval(), tokenizer


@torch.inference_mode()
def predict_fine_tuned(texts, model, tokenizer, batch_size=32):
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    texts = [texts] if isinstance(texts, str) else list(texts)
    results = []
    for start in range(0, len(texts), batch_size):
        batch = texts[start : start + batch_size]
        inputs = tokenize_texts(batch, tokenizer).to(model.device)
        logits = model(**inputs).logits.float()
        predictions = logits.argmax(dim=-1).tolist()
        probabilities = logits.softmax(dim=-1).cpu().numpy()
        results.extend(
            {"text": text, "prediction": prediction, "probabilities": scores}
            for text, prediction, scores in zip(batch, predictions, probabilities)
        )
    return results


def predict_baseline(texts, model, tokenizer, encoder, batch_size=32):
    texts = [texts] if isinstance(texts, str) else list(texts)
    if not texts:
        return []
    embeddings = get_embeddings(texts, tokenizer, encoder, batch_size=batch_size)
    return [
        {"text": text, "prediction": int(prediction), "probabilities": scores}
        for text, prediction, scores in zip(
            texts, model.predict(embeddings), model.predict_proba(embeddings)
        )
    ]


def save_confusion_matrix(labels, predictions, name, path):
    from matplotlib.figure import Figure

    figure = Figure(figsize=(5.5, 4.5), layout="constrained")
    axis = figure.subplots()
    ConfusionMatrixDisplay.from_predictions(
        labels,
        predictions,
        labels=list(LABELS),
        display_labels=list(LABELS.values()),
        cmap="Blues",
        values_format="d",
        ax=axis,
    )
    axis.set_title(f"Confusion matrix — {name}")
    figure.savefig(path, dpi=140)


def comparison_report(labels, fine_tuned, baseline):
    sections = [f"Model comparison on held-out test ({len(labels)} texts)"]
    f1_scores = []
    for name, predictions in [("Fine-tuned", fine_tuned), ("Baseline", baseline)]:
        report = classification_report(
            labels,
            predictions,
            labels=list(LABELS),
            target_names=list(LABELS.values()),
            digits=4,
            zero_division=0,
        )
        macro_f1 = f1_score(labels, predictions, average="macro")
        f1_scores.append(macro_f1)
        accuracy = accuracy_score(labels, predictions)
        sections.append(f"{name}\nMacro F1: {macro_f1:.4f}\nAccuracy: {accuracy:.4f}\n\n{report}")

    fine_tuned_f1, baseline_f1 = f1_scores
    change = (fine_tuned_f1 - baseline_f1) * 100
    sections.append(f"Macro F1 change: {change:+.2f} percentage points")
    if baseline_f1:
        sections.append(f"Relative change: {change / baseline_f1:+.2f}%")
    return "\n\n".join(sections) + "\n"


def main():
    parser = argparse.ArgumentParser(description="Compare sentiment models on the held-out set.")
    parser.add_argument("--data", type=Path, default=DATA_PATH)
    args = parser.parse_args()

    _, test = split_dataset(load_dataset(args.data))
    fine_tuned_model, fine_tuned_tokenizer = load_fine_tuned()
    baseline_model = joblib.load(BASELINE_PATH)
    base_tokenizer = load_tokenizer()
    encoder = load_encoder()

    texts = EXAMPLES + test["text"].tolist()
    fine_tuned = predict_fine_tuned(texts, fine_tuned_model, fine_tuned_tokenizer)
    baseline = predict_baseline(texts, baseline_model, base_tokenizer, encoder)
    for tuned, base in zip(fine_tuned[: len(EXAMPLES)], baseline[: len(EXAMPLES)]):
        print(tuned["text"])
        for name, result in [("Fine-tuned", tuned), ("Baseline", base)]:
            scores = ", ".join(
                f"{label} {score:.1%}"
                for label, score in zip(LABELS.values(), result["probabilities"])
            )
            print(f"  {name}: {LABELS[result['prediction']]} ({scores})")
        print(f"  Agreement: {'yes' if tuned['prediction'] == base['prediction'] else 'no'}")

    labels = test["label"].tolist()
    tuned_preds = [item["prediction"] for item in fine_tuned[len(EXAMPLES) :]]
    base_preds = [item["prediction"] for item in baseline[len(EXAMPLES) :]]

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    save_confusion_matrix(
        labels, tuned_preds, "Fine-tuned", REPORT_DIR / "confusion_matrix_finetuned.png",
    )
    save_confusion_matrix(
        labels, base_preds, "Baseline", REPORT_DIR / "confusion_matrix_baseline.png",
    )
    report = comparison_report(labels, tuned_preds, base_preds)
    print(f"\n{report}", end="")
    (REPORT_DIR / "comparison_results.txt").write_text(report, encoding="utf-8")

    PREDICTIONS_PATH.parent.mkdir(parents=True, exist_ok=True)
    predictions = test[["text", "label"]].rename(columns={"label": "true_label"})
    predictions = predictions.assign(pred_label=tuned_preds, baseline_pred=base_preds)
    predictions.to_csv(PREDICTIONS_PATH, index=False)


if __name__ == "__main__":
    main()
