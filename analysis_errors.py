import argparse
from pathlib import Path

import pandas as pd

from data import LABELS


def error_rate(count, total):
    return f"{count}/{total} ({count / total:.1%})" if total else "n/a"


def build_report(predictions):
    texts = predictions["text"]
    wrong = predictions["true_label"] != predictions["pred_label"]
    errors = predictions.loc[wrong]
    negatives = predictions["true_label"] == 0
    positives = predictions["true_label"] == 1
    lengths = texts.str.len()
    mean_error_length = f"{lengths[wrong].mean():.1f}" if wrong.any() else "n/a"
    lines = [
        "Fine-tuned model error analysis",
        f"Total errors: {error_rate(len(errors), len(predictions))}",
        f"False positives: {error_rate((wrong & negatives).sum(), negatives.sum())}",
        f"False negatives: {error_rate((wrong & positives).sum(), positives.sum())}",
        f"Mean length of all texts: {lengths.mean():.1f} characters",
        f"Mean length of misclassified texts: {mean_error_length} characters",
        "",
        "Error rates by wording",
    ]
    for name, pattern in (
        ("Negation (no, not, never, n't)", r"\b(?:no|not|never)\b|n['’]t\b"),
        (
            "Contrast (but, however, although, though, yet, despite)",
            r"\b(?:but|however|although|though|yet|despite)\b",
        ),
    ):
        matches = texts.str.contains(pattern, case=False)
        with_marker = error_rate((wrong & matches).sum(), matches.sum())
        without_marker = error_rate((wrong & ~matches).sum(), (~matches).sum())
        lines.append(f"{name}: {with_marker} with markers, {without_marker} without")

    for label, heading in ((0, "False positive examples"), (1, "False negative examples")):
        lines.extend(["", heading])
        examples = errors.loc[errors["true_label"] == label].head(5)
        if examples.empty:
            lines.append("No examples.")
        for row in examples.itertuples(index=False):
            actual = LABELS[row.true_label]
            predicted = LABELS[row.pred_label]
            lines.append(f"- {row.text} (true: {actual}, predicted: {predicted})")

    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description="Analyze held-out sentiment predictions.")
    parser.add_argument("--predictions", type=Path, default=Path("artifacts/test_predictions.csv"))
    parser.add_argument("--output", type=Path, default=Path("reports/error_analysis.txt"))
    args = parser.parse_args()

    predictions = pd.read_csv(args.predictions, dtype={"text": str}, keep_default_na=False)
    report = build_report(predictions)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(report, encoding="utf-8")
    print(report, end="")


if __name__ == "__main__":
    main()
