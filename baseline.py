import argparse
from pathlib import Path

import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, f1_score

from data import DATA_PATH, LABELS, load_dataset, split_dataset
from embeddings import get_embeddings, load_encoder
from tokenization import load_tokenizer, tokenize_texts


BASELINE_PATH = Path("artifacts/baseline_model.pkl")
BASELINE_REPORT = Path("reports/baseline_results.txt")


def main():
    parser = argparse.ArgumentParser(description="Train logistic regression on frozen CLS embeddings.")
    parser.add_argument("--data", type=Path, default=DATA_PATH)
    args = parser.parse_args()

    train, test = split_dataset(load_dataset(args.data))
    tokenizer = load_tokenizer()
    encoder = load_encoder()
    examples = ["This movie was great!", "Terrible movie, waste of time."]
    print(f"Example inputs:\n{tokenize_texts(examples, tokenizer)['input_ids']}")
    print(f"Example embeddings: {get_embeddings(examples, tokenizer, encoder).shape}")

    train_embeddings = get_embeddings(train["text"].tolist(), tokenizer, encoder)
    test_embeddings = get_embeddings(test["text"].tolist(), tokenizer, encoder)
    model = LogisticRegression(max_iter=1000, n_jobs=-1).fit(train_embeddings, train["label"])
    predictions = model.predict(test_embeddings)
    report = classification_report(
        test["label"], predictions, labels=list(LABELS), target_names=list(LABELS.values()),
        digits=4, zero_division=0,
    )
    macro_f1 = f1_score(test["label"], predictions, average="macro")
    result = f"Baseline on held-out test ({len(test)} texts)\n\n{report}\nMacro F1: {macro_f1:.4f}\n"
    print(result)

    BASELINE_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, BASELINE_PATH)
    BASELINE_REPORT.parent.mkdir(parents=True, exist_ok=True)
    BASELINE_REPORT.write_text(result, encoding="utf-8")


if __name__ == "__main__":
    main()
