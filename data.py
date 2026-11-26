import argparse
from pathlib import Path

import pandas as pd
from huggingface_hub import hf_hub_download
from sklearn.model_selection import train_test_split


SEED = 42
LABELS = {0: "Negative", 1: "Positive"}
DATA_PATH = Path("data/sst2.csv")
SAMPLE_SIZE = 4_000
SST2_REVISION = "8d51e7e4887a4caaa95b3fbebbf53c0490b58bbb"


def prepare_dataset():
    source = hf_hub_download(
        repo_id="stanfordnlp/sst2",
        repo_type="dataset",
        filename="data/train-00000-of-00001.parquet",
        revision=SST2_REVISION,
    )
    frame = pd.read_parquet(source, columns=["sentence", "label"])
    frame = frame.rename(columns={"sentence": "text"})
    frame["text"] = frame["text"].str.split().str.join(" ")
    frame = frame[frame["text"].ne("")].drop_duplicates("text", keep=False)
    sample, _ = train_test_split(
        frame, train_size=SAMPLE_SIZE, stratify=frame["label"], random_state=SEED
    )
    return sample.reset_index(drop=True)


def load_dataset(path=DATA_PATH):
    frame = pd.read_csv(path, dtype={"text": str}, keep_default_na=False)
    if not {"text", "label"}.issubset(frame.columns):
        raise ValueError("The CSV must contain text and label columns.")
    if frame["text"].str.strip().eq("").any():
        raise ValueError("The CSV contains empty text.")
    if set(frame["label"]) != LABELS.keys():
        raise ValueError("The CSV must contain both labels: 0 (negative) and 1 (positive).")
    return frame.assign(label=frame["label"].astype(int))


def split_dataset(frame):
    return train_test_split(frame, test_size=0.2, stratify=frame["label"], random_state=SEED)


def main():
    parser = argparse.ArgumentParser(description="Create a stratified SST-2 sample.")
    parser.add_argument("--output", type=Path, default=DATA_PATH)
    args = parser.parse_args()

    frame = prepare_dataset()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(args.output, index=False)
    print(f"Saved {len(frame)} rows to {args.output}")


if __name__ == "__main__":
    main()
