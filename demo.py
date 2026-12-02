"""配套 · 命令行入口
文件：demo.py

单文件 Gradio 推理 Demo，输入一段中文金融文本，输出预测标签和三类置信度。
默认加载 results/finbert_focal/seed42/model（FinBERT+Focal）；支持 --backend svm 切换到 SVM 模型；test 数据不参与模型选择。

用法：
  python demo.py                      # 启动 Gradio 网页（默认 http://127.0.0.1:7860）
  python demo.py --self-test          # 不启动网页，只跑一条测试文本
  python demo.py --backend svm        # 使用 SVM 后端
  python demo.py --port 8080          # 指定端口

输出：本地 Gradio 网页界面，显示预测标签与消极/中性/积极三类置信度；不生成数据文件。
"""

from __future__ import annotations

import argparse
from pathlib import Path

import gradio as gr
import joblib
import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parent
LABELS = ["消极", "中性", "积极"]
DEFAULT_MODEL = REPO_ROOT / "results" / "finbert_focal" / "seed42" / "model"
SVM_MODEL = REPO_ROOT / "results" / "svm" / "seed42" / "model.joblib"
MAX_LEN = 96


class TransformerPredictor:
    def __init__(self, model_dir: Path):
        if not model_dir.exists():
            raise FileNotFoundError(f"找不到模型：{model_dir}")
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_dir, local_files_only=True)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model.to(self.device)
        self.model.eval()

    def predict(self, text: str) -> dict[str, float]:
        enc = self.tokenizer(
            [text],
            truncation=True,
            max_length=MAX_LEN,
            padding=True,
            return_tensors="pt",
        )
        enc = {key: value.to(self.device) for key, value in enc.items()}
        with torch.no_grad():
            logits = self.model(**enc).logits
        probs = torch.softmax(logits, dim=-1).cpu().numpy()[0]
        return {label: float(probs[i]) for i, label in enumerate(LABELS)}


class SVMPredictor:
    def __init__(self, model_path: Path):
        if not model_path.exists():
            raise FileNotFoundError(f"找不到 SVM 模型：{model_path}")
        obj = joblib.load(model_path)
        self.pipeline = obj["pipeline"]

    def predict(self, text: str) -> dict[str, float]:
        probs = self.pipeline.predict_proba([text])[0]
        classes = list(self.pipeline.classes_)
        if classes != [0, 1, 2]:
            probs = probs[[classes.index(i) for i in [0, 1, 2]]]
        return {label: float(probs[i]) for i, label in enumerate(LABELS)}


def load_predictor(backend: str, model_dir: Path):
    if backend == "svm":
        return SVMPredictor(SVM_MODEL)
    return TransformerPredictor(model_dir)


def make_app(predictor) -> gr.Blocks:
    def predict(text: str):
        text = (text or "").strip()
        if not text:
            return {"请输入一段文本": 1.0}, {"错误": "输入为空"}
        scores = predictor.predict(text)
        best = max(scores, key=scores.get)
        ordered = {label: round(scores[label], 4) for label in LABELS}
        return {best: scores[best]}, ordered

    with gr.Blocks(title="中文金融情感分析 Demo") as app:
        gr.Markdown(
            "# 中文金融情感分析 Demo\n"
            "输入一段中文金融/股吧文本，输出 **消极 / 中性 / 积极** 三类置信度。\n\n"
            "> 模型在 MapFinSA 中文股吧短文本上训练，仅用于课程演示，不构成投资建议。"
        )
        with gr.Row():
            with gr.Column(scale=3):
                textbox = gr.Textbox(
                    label="输入文本",
                    lines=5,
                    placeholder="例如：公司预计上半年净利润同比增长 30%～50%",
                )
                with gr.Row():
                    clear_btn = gr.Button("清空")
                    submit_btn = gr.Button("开始分析", variant="primary")
            with gr.Column(scale=2):
                label_out = gr.Label(label="预测标签", num_top_classes=3)
                score_out = gr.JSON(label="三类置信度")
        gr.Examples(
            examples=[
                ["公司预计上半年净利润同比增长30%～50%，业绩超出市场预期"],
                ["这只股票明天肯定大跌，赶紧跑"],
                ["公司公告称董事会换届，具体经营计划尚未披露"],
                ["今天大盘震荡，成交量和昨天差不多"],
            ],
            inputs=textbox,
            label="示例",
        )
        submit_btn.click(predict, inputs=textbox, outputs=[label_out, score_out])
        textbox.submit(predict, inputs=textbox, outputs=[label_out, score_out])
        clear_btn.click(lambda: ("", None, None), outputs=[textbox, label_out, score_out])
    return app


def main() -> int:
    parser = argparse.ArgumentParser(description="中文金融情感分析 Gradio Demo")
    parser.add_argument("--backend", choices=["transformer", "svm"], default="transformer")
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--self-test", action="store_true", help="不启动网页，只跑一条文本")
    args = parser.parse_args()

    predictor = load_predictor(args.backend, args.model_dir)
    if args.self_test:
        print(predictor.predict("公司预计上半年净利润同比增长30%～50%"))
        return 0

    app = make_app(predictor)
    app.launch(server_name="127.0.0.1", server_port=args.port, share=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
