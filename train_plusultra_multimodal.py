#!/usr/bin/env python3
"""
PlusUltra-VL-8B Full Multimodal Fine-Tuning Script (Unsloth QLoRA + FastVisionModel)
Trains Vision + Coding + Reasoning + Math + General Chat on Kaggle Free GPU (T4 x2).

Base Model: unsloth/Qwen3-VL-8B-Instruct-unsloth-bnb-4bit
6-Dataset Multimodal Mix:
  1. unsloth/LaTeX_OCR (Vision OCR / Math-to-LaTeX)
  2. HuggingFaceH4/llava-instruct-mix-vsft (General Multimodal Vision Chat - streamed)
  3. IFM/Code-Reasoning (Sept 2026 K2 Horizon code-thinking-hard - streamed)
  4. open-r1/codeforces-cots (DeepSeek-R1 Python competitive coding CoT - streamed)
  5. bespokelabs/Bespoke-Stratos-17k (DeepSeek-R1 coding/math/science reasoning)
  6. glaiveai/glaive-code-assistant-v2 (Multi-language software engineering)
"""

import os
import subprocess
import time

os.environ["CUDA_VISIBLE_DEVICES"] = "0"
os.environ["TOKENIZERS_PARALLELISM"] = "false"


def run_cmd(cmd):
    print(f"\n>>> Running: {cmd}", flush=True)
    subprocess.run(cmd, shell=True, check=True)


def install_dependencies():
    run_cmd("nvidia-smi")
    run_cmd("pip install -q --upgrade unsloth unsloth_zoo pillow")


def build_multimodal_samples():
    from datasets import load_dataset

    samples = []

    # 1. Vision OCR: unsloth/LaTeX_OCR (600 image+text examples)
    try:
        print("Loading 1/6: unsloth/LaTeX_OCR...", flush=True)
        ocr_ds = load_dataset("unsloth/LaTeX_OCR", split="train").shuffle(seed=42).select(range(600))
        for ex in ocr_ds:
            samples.append({
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": "Transcribe the mathematical expression in this image into clean LaTeX."},
                            {"type": "image", "image": ex["image"]},
                        ],
                    },
                    {
                        "role": "assistant",
                        "content": [{"type": "text", "text": ex["text"]}],
                    },
                ]
            })
        print(f"  -> Added {len(ocr_ds)} Vision OCR samples", flush=True)
    except Exception as e:
        print(f"  -> Skipped LaTeX_OCR: {e}", flush=True)

    # 2. General Multimodal Vision: HuggingFaceH4/llava-instruct-mix-vsft (streamed 600 examples)
    try:
        print("Loading 2/6: HuggingFaceH4/llava-instruct-mix-vsft (streamed)...", flush=True)
        vis_stream = load_dataset("HuggingFaceH4/llava-instruct-mix-vsft", split="train", streaming=True)
        added = 0
        for i, ex in enumerate(vis_stream):
            imgs = ex.get("images") or []
            msgs = ex.get("messages") or []
            if imgs and len(msgs) >= 2:
                user_text = " ".join(
                    c.get("text", "") for c in msgs[0].get("content", []) if c.get("type") == "text"
                ).strip() or "Describe this image in detail."
                asst_text = " ".join(
                    c.get("text", "") for c in msgs[1].get("content", []) if c.get("type") == "text"
                ).strip()
                if asst_text:
                    samples.append({
                        "messages": [
                            {
                                "role": "user",
                                "content": [
                                    {"type": "text", "text": user_text},
                                    {"type": "image", "image": imgs[0]},
                                ],
                            },
                            {
                                "role": "assistant",
                                "content": [{"type": "text", "text": asst_text}],
                            },
                        ]
                    })
                    added += 1
            if added >= 600 or i >= 2500:
                break
        print(f"  -> Added {added} General Vision Chat samples", flush=True)
    except Exception as e:
        print(f"  -> Skipped llava-instruct-mix-vsft: {e}", flush=True)

    # 3. Competitive Python CoT: open-r1/codeforces-cots (streamed 800 examples)
    try:
        print("Loading 3/6: open-r1/codeforces-cots (streamed)...", flush=True)
        cf_stream = load_dataset("open-r1/codeforces-cots", "solutions_py_decontaminated", split="train", streaming=True)
        added = 0
        for i, ex in enumerate(cf_stream):
            msgs = ex.get("messages") or []
            if len(msgs) >= 2:
                u = msgs[0].get("content", "")
                a = msgs[1].get("content", "")
                if u and a and len(u) + len(a) < 10000:
                    samples.append({
                        "messages": [
                            {"role": "user", "content": [{"type": "text", "text": u}]},
                            {"role": "assistant", "content": [{"type": "text", "text": a}]},
                        ]
                    })
                    added += 1
            if added >= 800 or i >= 3500:
                break
        print(f"  -> Added {added} Codeforces-CoT samples", flush=True)
    except Exception as e:
        print(f"  -> Skipped codeforces-cots: {e}", flush=True)

    # 4. Multi-domain Reasoning: bespokelabs/Bespoke-Stratos-17k (800 examples)
    try:
        print("Loading 4/6: bespokelabs/Bespoke-Stratos-17k...", flush=True)
        bs_ds = load_dataset("bespokelabs/Bespoke-Stratos-17k", split="train").shuffle(seed=42).select(range(800))
        added = 0
        for ex in bs_ds:
            convs = ex.get("conversations") or []
            if len(convs) >= 2:
                u = convs[0].get("value", "")
                a = convs[1].get("value", "")
                if u and a and len(u) + len(a) < 10000:
                    samples.append({
                        "messages": [
                            {"role": "user", "content": [{"type": "text", "text": u}]},
                            {"role": "assistant", "content": [{"type": "text", "text": a}]},
                        ]
                    })
                    added += 1
        print(f"  -> Added {added} Bespoke-Stratos samples", flush=True)
    except Exception as e:
        print(f"  -> Skipped Bespoke-Stratos-17k: {e}", flush=True)

    # 5. Practical Multi-Language Coding: glaiveai/glaive-code-assistant-v2 (800 examples)
    try:
        print("Loading 5/6: glaiveai/glaive-code-assistant-v2...", flush=True)
        gl_ds = load_dataset("glaiveai/glaive-code-assistant-v2", split="train").shuffle(seed=42).select(range(800))
        for ex in gl_ds:
            samples.append({
                "messages": [
                    {"role": "user", "content": [{"type": "text", "text": ex["question"]}]},
                    {"role": "assistant", "content": [{"type": "text", "text": ex["answer"]}]},
                ]
            })
        print(f"  -> Added {len(gl_ds)} Glaive Code samples", flush=True)
    except Exception as e:
        print(f"  -> Skipped glaive-code-assistant-v2: {e}", flush=True)

    # 6. Latest Code Thinking (Sept 2026): IFM/Code-Reasoning (streamed 600 examples)
    try:
        print("Loading 6/6: IFM/Code-Reasoning (code-thinking-hard, streamed)...", flush=True)
        ifm_stream = load_dataset("IFM/Code-Reasoning", "code-thinking-hard", split="train", streaming=True)
        added = 0
        for i, ex in enumerate(ifm_stream):
            txt = ex.get("text", "")
            if txt and 150 < len(txt) < 9000:
                samples.append({
                    "messages": [
                        {"role": "user", "content": [{"type": "text", "text": "Solve the following coding challenge with deep step-by-step reasoning."}]},
                        {"role": "assistant", "content": [{"type": "text", "text": txt}]},
                    ]
                })
                added += 1
            if added >= 600 or i >= 3000:
                break
        print(f"  -> Added {added} IFM/Code-Reasoning samples", flush=True)
    except Exception as e:
        print(f"  -> Skipped IFM/Code-Reasoning: {e}", flush=True)

    import random
    random.Random(42).shuffle(samples)
    print(f"\nTotal PlusUltra multimodal samples ready: {len(samples)}", flush=True)
    return samples


def main():
    t0 = time.time()
    install_dependencies()

    from unsloth import FastVisionModel
    from unsloth.trainer import UnslothVisionDataCollator
    from trl import SFTConfig, SFTTrainer

    MODEL_NAME = "unsloth/Qwen3-VL-8B-Instruct-unsloth-bnb-4bit"
    OUTPUT_DIR = "/kaggle/working/outputs_vl" if os.path.exists("/kaggle/working") else "./outputs_vl"
    SAVE_DIR = "/kaggle/working/plusultra-vl-8b-lora" if os.path.exists("/kaggle/working") else "./plusultra-vl-8b-lora"
    HF_REPO_ID = "NetherMite/plusultra-vl-8b-lora"

    print(f"\nLoading {MODEL_NAME}...", flush=True)
    model, tokenizer = FastVisionModel.from_pretrained(
        MODEL_NAME,
        load_in_4bit=True,
        use_gradient_checkpointing="unsloth",
    )

    model = FastVisionModel.get_peft_model(
        model,
        finetune_vision_layers=True,
        finetune_language_layers=True,
        finetune_attention_modules=True,
        finetune_mlp_modules=True,
        r=16,
        lora_alpha=16,
        lora_dropout=0,
        bias="none",
        random_state=42,
    )

    train_samples = build_multimodal_samples()

    FastVisionModel.for_training(model)
    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        data_collator=UnslothVisionDataCollator(model, tokenizer),
        train_dataset=train_samples,
        args=SFTConfig(
            per_device_train_batch_size=1,
            gradient_accumulation_steps=4,
            warmup_steps=15,
            max_steps=350,
            learning_rate=2e-4,
            fp16=True,
            bf16=False,
            logging_steps=10,
            save_strategy="steps",
            save_steps=100,
            save_total_limit=2,
            optim="adamw_8bit",
            weight_decay=0.01,
            lr_scheduler_type="cosine",
            seed=42,
            output_dir=OUTPUT_DIR,
            report_to="none",
            remove_unused_columns=False,
            dataset_text_field="",
            dataset_kwargs={"skip_prepare_dataset": True},
            max_length=2048,
        ),
    )

    stats = trainer.train()
    print(f"\nPlusUltra-VL-8B training done in {stats.metrics['train_runtime']:.1f}s | Loss: {stats.metrics['train_loss']:.4f}", flush=True)

    model.save_pretrained(SAVE_DIR)
    tokenizer.save_pretrained(SAVE_DIR)
    print(f"Saved multimodal LoRA adapter to {SAVE_DIR}", flush=True)

    hf_token = os.environ.get("HF_TOKEN")
    if not hf_token:
        try:
            from kaggle_secrets import UserSecretsClient
            hf_token = UserSecretsClient().get_secret("HF_TOKEN")
        except Exception:
            pass

    if hf_token:
        model.push_to_hub(HF_REPO_ID, token=hf_token)
        tokenizer.push_to_hub(HF_REPO_ID, token=hf_token)
        print(f"Pushed PlusUltra-VL-8B to https://huggingface.co/{HF_REPO_ID}", flush=True)

    print(f"Total wall time: {(time.time() - t0)/60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
