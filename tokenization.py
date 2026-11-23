from transformers import AutoTokenizer


MODEL_NAME = "distilbert/distilbert-base-uncased"
MAX_LENGTH = 128


def load_tokenizer(model_name=MODEL_NAME):
    return AutoTokenizer.from_pretrained(model_name)


def tokenize_texts(texts, tokenizer, max_length=MAX_LENGTH):
    return tokenizer(
        texts,
        padding=True,
        truncation=True,
        max_length=max_length,
        return_tensors="pt",
    )


def explain_tokenization(text, tokenizer):
    tokens = tokenizer.tokenize(text)
    print(f"Text: {text}")
    print(f"Tokens: {tokens}")
    print(f"Token IDs: {tokenizer.convert_tokens_to_ids(tokens)}")
    print(f"Token count: {len(tokens)}")


def main():
    tokenizer = load_tokenizer()
    print(f"Vocabulary size: {tokenizer.vocab_size}")
    print(f"Model limit: {tokenizer.model_max_length}")

    text = "This movie was absolutely amazing!"
    encoded = tokenizer(text)
    print(encoded)
    print(f"Token count with special tokens: {len(encoded['input_ids'])}")
    print(f"Decoded: {tokenizer.decode(encoded['input_ids'])}")

    texts = ["This movie was great!", "Terrible movie, waste of time."]
    batch = tokenize_texts(texts, tokenizer)
    print(f"Batch shape: {batch['input_ids'].shape}")
    print(f"Attention mask:\n{batch['attention_mask']}")

    print(f"CLS: {tokenizer.cls_token} (ID: {tokenizer.cls_token_id})")
    print(f"SEP: {tokenizer.sep_token} (ID: {tokenizer.sep_token_id})")
    print(f"PAD: {tokenizer.pad_token} (ID: {tokenizer.pad_token_id})")
    single = tokenize_texts([text], tokenizer)
    print(f"Input IDs: {single['input_ids']}")
    print(f"Decoded: {tokenizer.decode(single['input_ids'][0])}")

    explain_tokenization("Transformers are amazing!", tokenizer)


if __name__ == "__main__":
    main()
