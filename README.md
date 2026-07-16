# Fine-Tuning Large Language Models

Two hands-on notebooks comparing **full supervised fine-tuning (SFT)** and **parameter-efficient fine-tuning with LoRA (PEFT)** on the same base model and dataset, so the two approaches can be compared side by side.

The base model is [`Qwen/Qwen2.5-0.5B-Instruct`](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct), fine-tuned on a Lamini documentation Q&A dataset using [Hugging Face `transformers`](https://github.com/huggingface/transformers), [`trl`](https://github.com/huggingface/trl) (`SFTTrainer`), and [`peft`](https://github.com/huggingface/peft) for the LoRA adapters.

## Notebooks

| Notebook | Approach | Description |
|---|---|---|
| [`supervised-fine-tuning.ipynb`](supervised-fine-tuning.ipynb) | Full SFT | Updates every weight of the model. More compute/memory-intensive but can reach a higher ceiling. Includes a before/after qualitative comparison. |
| [`peft-lora-fine-tuning.ipynb`](peft-lora-fine-tuning.ipynb) | LoRA (PEFT) | Freezes the base model and trains only small low-rank adapter matrices. Faster and far lighter on memory. Includes quantitative eval metrics, a qualitative comparison, and reloading the saved adapter for inference. |

Each notebook walks through the same pipeline: pick a compute device → load & split the dataset → load the base model → configure and run training → evaluate → save the fine-tuned model/adapter for later reuse. Markdown cells throughout each notebook explain what every step does and why.

## Project structure

```
.
├── data/
│   └── lamini_docs.jsonl        # Q&A dataset (question/answer pairs) used for fine-tuning
├── helper.py                    # Shared utilities: dataset loading, model/tokenizer loading, inference helpers
├── main.py                      # Placeholder entry point (not part of the fine-tuning workflow)
├── peft-lora-fine-tuning.ipynb  # LoRA / PEFT fine-tuning notebook
├── supervised-fine-tuning.ipynb # Full fine-tuning notebook
└── pyproject.toml               # Project dependencies (managed with uv)
```

Trained outputs (`lamini_docs_-1_steps/`, `lamini_docs_lora_-1_steps/`, checkpoints, logs) are written locally by the notebooks and are git-ignored — they are not part of this repository.

## Setup

This project uses [`uv`](https://docs.astral.sh/uv/) and requires Python 3.13 (see `.python-version`).

1. Install dependencies:
   ```bash
   uv sync
   ```
2. (Optional but recommended) Create a `.env` file at the repo root with a Hugging Face token, to avoid rate limits when downloading the base model:
   ```
   HF_TOKEN=your_hugging_face_token
   ```
3. Open either notebook (VS Code, JupyterLab, etc.), select the `uv`-managed kernel, and run the cells top to bottom.

## Device support

Both notebooks auto-detect the best available device: Apple Silicon (`mps`), NVIDIA GPU (`cuda`), or CPU as a fallback.
