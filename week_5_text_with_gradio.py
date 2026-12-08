import os
from pathlib import Path

import gradio as gr
import joblib


def main():
    app_dir = Path(__file__).resolve().parent
    cv = joblib.load(app_dir / "cv.pkl")
    model = joblib.load(app_dir / "model.pkl")

    def predict(headline):
        return model.predict(cv.transform([headline]))[0]

    demo = gr.Interface(fn=predict, inputs="text", outputs="text")
    on_render = os.environ.get("RENDER") == "true"
    demo.launch(
        server_name="0.0.0.0" if on_render else "127.0.0.1",
        server_port=int(os.environ.get("PORT", "10000")) if on_render else None,
        share=False,
        inbrowser=not on_render,
    )


if __name__ == "__main__":
    main()
