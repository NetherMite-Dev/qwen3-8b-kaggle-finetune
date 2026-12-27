#!/usr/bin/env python3
"""
Qwen3-8B Super Coder & Reasoner Fine-Tuning Script (Unsloth QLoRA)
Optimized for Kaggle Free GPU (T4 x2, 16 GB VRAM per card) & Google Colab T4.

Base Model: unsloth/Qwen3-8B-unsloth-bnb-4bit (Apache 2.0)
4-Dataset Blend:
  1. IFM/Code-Reasoning (code-thinking-hard, Sept 2026 K2 Horizon - streamed)
  2. open-r1/codeforces-cots (solutions_py_decontaminated - DeepSeek-R1 Python CoT)
  3. bespokelabs/Bespoke-Stratos-17k (DeepSeek-R1 coding/math/science reasoning)
  4. glaiveai/glaive-code-assistant-v2 (Multi-language software engineering Q&A)
"""

import os
import subprocess
import sys
import time

# Pin to GPU 0 so Unsloth QLoRA runs cleanly without DataParallel overhead on Kaggle T4 x2
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
os.environ["TOKENIZERS_PARALLELISM"] = "false"


def run_cmd(cmd):
    print(f"\n>>> Running: {cmd}", flush=True)
    subprocess.run(cmd, shell=True, check=True)


def install_dependencies():
    run_cmd("nvidia-smi")
    run_cmd("pip install -q --upgrade unsloth unsloth_zoo")


def load_blended_datasets(tokenizer):
    from datasets import Dataset, concatenate_datasets, load_dataset

    datasets_list = []

    # 1. IFM/Code-Reasoning (Sept 2026 - K2 Horizon code-thinking-hard, streamed)
    try:
        print("Loading 1/4: IFM/Code-Reasoning (code-thinking-hard, streamed)...", flush=True)
        stream = load_dataset(
            "IFM/Code-Reasoning",
            "code-thinking-hard",
            split="train",
            streaming=True,
        )
        rows = []
        for i, ex in enumerate(stream):
            text = ex.get("text", "")
            if text and 100 < len(text) < 12000:
                rows.append({"text": text})
            if len(rows) >= 1200 or i >= 6000:
                break
        if rows:
            datasets_list.append(Dataset.from_list(rows))
            print(f"  -> Loaded {len(rows)} rows from IFM/Code-Reasoning", flush=True)
    except Exception as e:
        print(f"  -> Skipped IFM/Code-Reasoning due to: {e}", flush=True)

    # 2. open-r1/codeforces-cots (DeepSeek-R1 Python competitive programming CoT)
    try:
        print("Loading 2/4: open-r1/codeforces-cots (solutions_py_decontaminated)...", flush=True)
        cf_stream = load_dataset(
            "open-r1/codeforces-cots",
            "solutions_py_decontaminated",
            split="train",
            streaming=True,
        )
        rows = []
        for i, ex in enumerate(cf_stream):
            msgs = ex.get("messages")
            if msgs and isinstance(msgs, list) and len(msgs) >= 2:
                formatted = tokenizer.apply_chat_template(
                    msgs, tokenize=False, add_generation_prompt=False
                )
                if len(formatted) < 12000:
                    rows.append({"text": formatted})
            if len(rows) >= 1200 or i >= 5000:
                break
        if rows:
            datasets_list.append(Dataset.from_list(rows))
            print(f"  -> Loaded {len(rows)} rows from open-r1/codeforces-cots", flush=True)
    except Exception as e:
        print(f"  -> Skipped open-r1/codeforces-cots due to: {e}", flush=True)

    # 3. bespokelabs/Bespoke-Stratos-17k (DeepSeek-R1 coding/math/science reasoning)
    try:
        print("Loading 3/4: bespokelabs/Bespoke-Stratos-17k...", flush=True)
        bs_ds = load_dataset("bespokelabs/Bespoke-Stratos-17k", split="train").shuffle(seed=42).select(range(1200))

        def format_stratos(ex):
            msgs = []
            if ex.get("system"):
                msgs.append({"role": "system", "content": ex["system"]})
            for turn in ex.get("conversations", []):
                role = "user" if turn.get("from") in ("user", "human") else "assistant"
                msgs.append({"role": role, "content": turn.get("value", "")})
            return {"text": tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)}

        bs_formatted = bs_ds.map(format_stratos, remove_columns=bs_ds.column_names)
        datasets_list.append(bs_formatted)
        print(f"  -> Loaded {len(bs_formatted)} rows from Bespoke-Stratos-17k", flush=True)
    except Exception as e:
        print(f"  -> Skipped Bespoke-Stratos-17k due to: {e}", flush=True)

    # 4. glaiveai/glaive-code-assistant-v2 (Multi-language practical coding)
    try:
        print("Loading 4/4: glaiveai/glaive-code-assistant-v2...", flush=True)
        gl_ds = load_dataset("glaiveai/glaive-code-assistant-v2", split="train").shuffle(seed=42).select(range(1200))

        def format_glaive(ex):
            msgs = [
                {
                    "role": "system",
                    "content": "You are an elite software engineer and reasoning assistant. Write clean, production-grade code with concise, accurate explanations.",
                },
                {"role": "user", "content": ex["question"]},
                {"role": "assistant", "content": ex["answer"]},
            ]
            return {"text": tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)}

        gl_formatted = gl_ds.map(format_glaive, remove_columns=gl_ds.column_names)
        datasets_list.append(gl_formatted)
        print(f"  -> Loaded {len(gl_formatted)} rows from glaive-code-assistant-v2", flush=True)
    except Exception as e:
        print(f"  -> Skipped glaive-code-assistant-v2 due to: {e}", flush=True)

    if not datasets_list:
        raise RuntimeError("No datasets could be loaded. Check Internet access in Kaggle settings.")

    combined = concatenate_datasets(datasets_list).shuffle(seed=42)
    print(f"\nTotal blended training examples: {len(combined)}", flush=True)
    return combined


def main():
    t0 = time.time()
    install_dependencies()

    import torch
    from unsloth import FastLanguageModel
    from trl import SFTConfig, SFTTrainer

    MODEL_NAME = "unsloth/Qwen3-8B-unsloth-bnb-4bit"
    MAX_SEQ_LENGTH = 3072
    OUTPUT_DIR = "/kaggle/working/outputs" if os.path.exists("/kaggle/working") else "./outputs"
    SAVE_DIR = "/kaggle/working/qwen3-8b-super-coder-lora" if os.path.exists("/kaggle/working") else "./qwen3-8b-super-coder-lora"
    HF_REPO_ID = "NetherMite/qwen3-8b-super-coder-lora"

    print(f"\nLoading {MODEL_NAME} (max_seq_length={MAX_SEQ_LENGTH})...", flush=True)
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=MODEL_NAME,
        max_seq_length=MAX_SEQ_LENGTH,
        dtype=None,
        load_in_4bit=True,
    )

    model = FastLanguageModel.get_peft_model(
        model,
        r=32,
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ],
        lora_alpha=32,
        lora_dropout=0,
        bias="none",
        use_gradient_checkpointing="unsloth",
        random_state=42,
    )

    train_dataset = load_blended_datasets(tokenizer)

    print("\nStarting Unsloth QLoRA fine-tuning (450 steps, cosine schedule, r=32)...", flush=True)
    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=train_dataset,
        args=SFTConfig(
            dataset_text_field="text",
            max_length=MAX_SEQ_LENGTH,
            per_device_train_batch_size=2,
            gradient_accumulation_steps=4,
            warmup_ratio=0.05,
            max_steps=450,
            learning_rate=2e-4,
            fp16=True,
            bf16=False,
            logging_steps=15,
            save_strategy="steps",
            save_steps=150,
            save_total_limit=2,
            optim="adamw_8bit",
            weight_decay=0.01,
            lr_scheduler_type="cosine",
            seed=42,
            output_dir=OUTPUT_DIR,
            report_to="none",
        ),
    )

    stats = trainer.train()
    print(
        f"\nTraining complete in {stats.metrics['train_runtime']:.1f}s "
        f"| Final loss: {stats.metrics['train_loss']:.4f}",
        flush=True,
    )

    # Save LoRA adapter & tokenizer to persistent Kaggle output
    model.save_pretrained(SAVE_DIR)
    tokenizer.save_pretrained(SAVE_DIR)
    print(f"Saved LoRA adapter to {SAVE_DIR}", flush=True)

    # Optional auto-push to Hugging Face Hub if HF_TOKEN secret is configured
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
        print(f"Pushed LoRA adapter to https://huggingface.co/{HF_REPO_ID}", flush=True)
    else:
        print("No HF_TOKEN secret found — weights are saved in Kaggle Output (/kaggle/working/qwen3-8b-super-coder-lora).", flush=True)

    # Quick post-training evaluation on coding & reasoning
    print("\nRunning post-training verification prompt...", flush=True)
    FastLanguageModel.for_inference(model)
    test_messages = [
        {"role": "system", "content": "You are an elite software engineer and reasoning assistant."},
        {"role": "user", "content": "Write an O(n log n) Python function to find the length of the longest increasing subsequence and briefly explain the binary search invariant."},
    ]
    inputs = tokenizer.apply_chat_template(
        test_messages,
        tokenize=True,
        add_generation_prompt=True,
        return_tensors="pt",
    ).to("cuda")
    outputs = model.generate(
        input_ids=inputs,
        max_new_tokens=512,
        temperature=0.6,
        top_p=0.9,
        do_sample=True,
    )
    print("\n=== MODEL TEST OUTPUT ===", flush=True)
    print(tokenizer.decode(outputs[0][inputs.shape[-1]:], skip_special_tokens=True), flush=True)
    print(f"\nTotal wall time: {(time.time() - t0)/60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
