import argparse
from pathlib import Path

import seaborn as sns
import torch
from matplotlib.figure import Figure

from embeddings import load_encoder
from tokenization import load_tokenizer, tokenize_texts


@torch.no_grad()
def get_attention(text, tokenizer, model):
    batch = tokenize_texts([text], tokenizer)
    tokens = tokenizer.convert_ids_to_tokens(batch["input_ids"][0].tolist())
    outputs = model(**batch.to(model.device), output_attentions=True)
    return tokens, tuple(layer.cpu() for layer in outputs.attentions)


def visualize_attention(tokens, attention, layer=0, head=0, path=None):
    matrix = attention[layer][0, head]
    figure = Figure(figsize=(9, 7), layout="constrained")
    ax = figure.subplots()
    sns.heatmap(
        matrix.numpy(),
        xticklabels=tokens,
        yticklabels=tokens,
        cmap="viridis",
        vmin=0,
        vmax=1,
        ax=ax,
    )
    ax.set(title=f"Attention · Layer {layer}, Head {head}", xlabel="Keys", ylabel="Queries")
    if path is not None:
        figure.savefig(path, dpi=120)
    return figure


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=Path("reports/attention"))
    output_dir = parser.parse_args().output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = load_tokenizer()
    model = load_encoder(attn_implementation="eager")
    text = "The amazing movie won many awards"
    tokens, attention = get_attention(text, tokenizer, model)
    layer_count = len(attention)
    head_count = attention[0].shape[1]
    layers = (0, layer_count // 2, layer_count - 1)
    print(f"Attention type: {type(attention).__name__}")
    print(f"Number of layers: {layer_count}")
    print(f"First layer shape: {attention[0].shape}")
    print(f"First head shape: {attention[0][0, 0].shape}")

    summary = [f"Text: {text}", f"Layers: {layer_count}. Heads per layer: {head_count}."]
    summary.append("\nMean maximum key weight for each query, head 0:")
    layer_peaks = {}
    for layer in layers:
        layer_peaks[layer] = attention[layer][0, 0].amax(dim=-1).mean().item()
        summary.append(f"Layer {layer}: {layer_peaks[layer]:.3f}")
        path = output_dir / f"attention_layer{layer}_head0.png"
        visualize_attention(tokens, attention, layer, path=path)
    strongest_layer = max(layer_peaks, key=layer_peaks.get)
    summary.append(f"Layer {strongest_layer} has the highest mean peak weight of the three.")

    query_index = tokens.index("movie")
    summary.append("\nStrongest key for the query 'movie' in layer 0:")
    for head in range(min(head_count, 8)):
        weights = attention[0][0, head, query_index]
        key = weights.argmax().item()
        summary.append(f"Head {head}: {tokens[key]} ({weights[key]:.3f})")
        if head:
            path = output_dir / f"attention_layer0_head{head}.png"
            visualize_attention(tokens, attention, head=head, path=path)

    negative_text = "This movie was absolutely terrible and I hated it"
    tokens, attention = get_attention(negative_text, tokenizer, model)
    layer = layer_count - 1
    visualize_attention(tokens, attention, layer, path=output_dir / f"terrible_layer{layer}_head0.png")
    query_index = tokens.index("terrible")
    weights = attention[layer][0, 0, query_index]
    key = weights.argmax().item()
    other_words = (i for i in range(1, len(tokens) - 1) if i != query_index)
    context_key = max(other_words, key=lambda i: weights[i].item())
    summary.extend([
        f"\nText: {negative_text}",
        f"Layer {layer}, head 0. Strongest key for 'terrible': {tokens[key]} ({weights[key]:.3f}).",
        f"Among the other words, {tokens[context_key]} has the highest weight ({weights[context_key]:.3f}).",
    ])
    report = "\n".join(summary) + "\n"
    (output_dir / "attention_analysis.txt").write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
