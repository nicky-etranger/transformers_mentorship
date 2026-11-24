import numpy as np
import torch
from sklearn.metrics.pairwise import cosine_similarity
from transformers import AutoModel

from tokenization import MODEL_NAME, load_tokenizer, tokenize_texts


def choose_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def load_encoder(model_name=MODEL_NAME, device=None, **kwargs):
    model = AutoModel.from_pretrained(model_name, **kwargs)
    return model.to(device or choose_device()).eval()


@torch.no_grad()
def get_embeddings(texts, tokenizer, model, batch_size=32):
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    if len(texts) == 0:
        return np.empty((0, model.config.hidden_size), dtype=np.float32)

    embeddings = []
    for start in range(0, len(texts), batch_size):
        batch = tokenize_texts(texts[start:start + batch_size], tokenizer).to(model.device)
        hidden_state = model(**batch).last_hidden_state
        embeddings.append(hidden_state[:, 0, :].float().cpu().numpy())
    return np.vstack(embeddings)


def similarity(text1, text2, tokenizer, model):
    embeddings = get_embeddings([text1, text2], tokenizer, model)
    return float(cosine_similarity(embeddings[:1], embeddings[1:])[0, 0])


def main():
    tokenizer = load_tokenizer()
    model = load_encoder()
    print(model)

    texts = [
        "This movie was absolutely amazing!",
        "Terrible movie, waste of time.",
        "Pretty good, I liked it.",
        "Boring and too long.",
    ]
    tokens = tokenize_texts(texts[:1], tokenizer).to(model.device)
    with torch.no_grad():
        outputs = model(**tokens)
    cls_embedding = outputs.last_hidden_state[:, 0, :]
    print(f"Model output: {type(outputs).__name__}")
    print(f"Hidden state shape: {outputs.last_hidden_state.shape}")
    print(f"CLS embedding shape: {cls_embedding.shape}")
    print(f"First five CLS values: {cls_embedding[0, :5].tolist()}")

    embeddings = get_embeddings(texts, tokenizer, model)
    print(f"Embedding batch shape: {embeddings.shape} (expected (4, 768))")
    similar = similarity("Great movie!", "Amazing film!", tokenizer, model)
    different = similarity("Great movie!", "Terrible film!", tokenizer, model)
    print(f"Similar sentiment: {similar:.3f}")
    print(f"Different sentiment: {different:.3f}")


if __name__ == "__main__":
    main()
