import gradio as gr

from comparison import load_fine_tuned, predict_fine_tuned
from data import LABELS


def create_demo(model, tokenizer):
    def predict_sentiment(text):
        if not text or not text.strip():
            raise gr.Error("Enter an English movie review.")

        probabilities = predict_fine_tuned(text.strip(), model, tokenizer)[0]["probabilities"]
        return {label: float(probabilities[index]) for index, label in LABELS.items()}

    return gr.Interface(
        fn=predict_sentiment,
        inputs=gr.Textbox(
            lines=3,
            label="English movie review",
            placeholder="This movie was absolutely amazing!",
        ),
        outputs=gr.Label(num_top_classes=len(LABELS), label="Predicted sentiment"),
        title="Movie review sentiment",
        submit_btn="Analyze",
        flagging_mode="never",
        analytics_enabled=False,
    )


if __name__ == "__main__":
    create_demo(*load_fine_tuned()).launch(server_name="127.0.0.1", share=False)
