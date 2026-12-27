# Qwen3-8B Coding & Reasoning Fine-Tune (Free Kaggle T4 x2 / Colab T4)

Ready-to-run **Unsloth QLoRA** fine-tuning notebook for `unsloth/Qwen3-8B-unsloth-bnb-4bit` on a blended coding + step-by-step reasoning dataset.

## Stack
- **Base Model:** [`unsloth/Qwen3-8B-unsloth-bnb-4bit`](https://huggingface.co/unsloth/Qwen3-8B-unsloth-bnb-4bit) (Apache 2.0)
- **Datasets:** [`glaiveai/glaive-code-assistant-v2`](https://huggingface.co/datasets/glaiveai/glaive-code-assistant-v2) + [`unsloth/OpenMathReasoning-mini`](https://huggingface.co/datasets/unsloth/OpenMathReasoning-mini)
- **Hardware:** Free Kaggle `GPU T4 x2` (or Google Colab `T4`)
- **Output:** LoRA adapter saved to `/kaggle/working/qwen3-8b-code-reason-lora` (and auto-pushed to `NetherMite/qwen3-8b-code-reason-lora` if `HF_TOKEN` is set in Kaggle Secrets)

## Quick Launch
- **Kaggle:** Import `qwen3_8b_coding_reasoning_kaggle.ipynb`, enable **GPU T4 x2** and **Internet On**, then click **Save Version → Save & Run All (Commit)**.
- **Google Colab:** [Open directly in Colab](https://colab.research.google.com/github/NetherMite-Dev/qwen3-8b-kaggle-finetune/blob/main/qwen3_8b_coding_reasoning_kaggle.ipynb) (set Runtime → Change runtime type → **T4 GPU**).
