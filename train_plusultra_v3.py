"""
PlusUltra V3 — Gemma 4 12B Unified Multimodal + Pure-2026 Frontier Distillation
Optimized for Kaggle Free GPU T4 x2 (16 GB VRAM per GPU, 29 GB RAM, 12-hr limit).
Tuned for ~5.5-6.5 hr safe completion on T4 float32 with persistent /kaggle/working checkpoints
and flushed live step-loss logging.

Datasets (100% 2026 frontier-distilled, zero 2023/2024 data):
  1. aimar00/OpenFrontier-10K (Dec 2026, MIT, verified frontier coding & reasoning)
  2. DSFFGFG456/fable-5-coding-and-debugging-traces (Aug 2026, Claude Fable 5 traces)
  3. Jackrong/DeepSeek-V4.1-Flash-Nemotron-Competitive-Coding-Distill (Nov 2026, algorithms)
  4. r0b0tlab/qwen3.8-max-glm5.2-kimi-k3-distillation (Aug 2026, GLM-5.2 + Kimi K3 + Qwen3.8)
  5. greghavens/kimi-k3-coding-and-debugging-traces (Jul 2026, Kimi K3 coding & tool traces)
  6. ccore/ThreeJS-3D-Scenes-v2 (Nov 2026, Three.js / WebGL / HTML / JS 3D scenes)
  7. glyphsoftware/opus-4.6-frontend-development (Mar 2026, React / CSS / UI debugging CoT)
"""

import os
import sys
import gc
import json
import time
import random
import subprocess
from datetime import datetime, timezone

# Route Hugging Face downloads/cache to /tmp so /kaggle/working (19.5 GB) stays clean for outputs
os.environ["HF_HOME"] = "/tmp/hf_cache"
os.environ["HF_DATASETS_CACHE"] = "/tmp/hf_cache/datasets"
os.environ["TRANSFORMERS_CACHE"] = "/tmp/hf_cache/transformers"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")


def install_deps():
    print(">>> [1/6] Installing latest Unsloth & Gemma 4 dependencies...", flush=True)
    cmd = [sys.executable, "-m", "pip", "install", "-q", "--upgrade", "--no-deps", "unsloth", "unsloth_zoo"]
    try:
        subprocess.run(
            [sys.executable, "-m", "pip", "install", "-q", "unsloth", "trl", "bitsandbytes", "datasets", "accelerate", "pillow"],
            check=False,
        )
        subprocess.run(cmd, check=False)
    except Exception as e:
        print(f"    Warning during pip install (continuing): {e}", flush=True)


install_deps()

import torch
from datasets import load_dataset, Dataset
from transformers import TrainerCallback
from unsloth import FastVisionModel
from trl import SFTTrainer, SFTConfig

PRIMARY_MODEL = "unsloth/gemma-4-12b-it"
FALLBACK_MODEL = "unsloth/gemma-4-E4B-it-unsloth-bnb-4bit"
OUTPUT_DIR = "/kaggle/working/plusultra-v3-gemma4-12b-lora"
CKPT_DIR = "/kaggle/working/plusultra-v3-checkpoints"
MAX_SEQ_LENGTH = 2048
MAX_STEPS = 350
SEED = 3407

SYSTEM_THINK = (
    "<|think|>\n"
    "You are PlusUltra V3, an expert multimodal coding, software engineering, and deep-reasoning AI assistant. "
    "Think step by step carefully before writing clean, complete, production-ready code."
)
SYSTEM_DIRECT = (
    "You are PlusUltra V3, an expert multimodal coding, software engineering, and AI assistant. "
    "Provide clean, complete, production-ready code and concise technical explanations."
)


class LiveLossCallback(TrainerCallback):
    """Flushes step, loss, learning rate, and elapsed minutes directly to Kaggle Logs."""

    def __init__(self, start_time: float):
        self.start_time = start_time

    def on_log(self, args, state, control, logs=None, **kwargs):
        if not logs:
            return
        step = state.global_step
        loss = logs.get("loss")
        lr = logs.get("learning_rate")
        elapsed_m = (time.time() - self.start_time) / 60.0
        if loss is not None:
            lr_str = f"{lr:.2e}" if isinstance(lr, (int, float)) else str(lr)
            print(
                f"[PlusUltra V3 | Step {step}/{MAX_STEPS}] loss={loss:.4f} | lr={lr_str} | elapsed={elapsed_m:.1f}m",
                flush=True,
            )


def clip_text(s: str, max_chars: int = 5500) -> str:
    if not isinstance(s, str):
        return ""
    s = s.strip()
    return s[:max_chars] if len(s) > max_chars else s


def format_assistant_reply(content: str, reasoning: str = "") -> str:
    content = (content or "").strip()
    reasoning = (reasoning or "").strip()
    if reasoning:
        reasoning = clip_text(reasoning, 3000)
        return f"<|channel>thought\n{reasoning}\n<channel|>{content}"
    return content


def build_chat_example(user_msg: str, assistant_msg: str, reasoning: str = "", source: str = ""):
    user_msg = clip_text(user_msg, 2400)
    assistant_msg = clip_text(assistant_msg, 4800)
    if len(user_msg) < 12 or len(assistant_msg) < 25:
        return None
    use_think = bool(reasoning and len(reasoning.strip()) > 20)
    sys_prompt = SYSTEM_THINK if use_think else SYSTEM_DIRECT
    final_assistant = format_assistant_reply(assistant_msg, reasoning if use_think else "")
    return {
        "messages": [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": user_msg},
            {"role": "assistant", "content": final_assistant},
        ],
        "source": source,
    }


def extract_from_messages_list(msgs, source: str):
    if isinstance(msgs, str):
        try:
            msgs = json.loads(msgs)
        except Exception:
            return None
    if not isinstance(msgs, list) or len(msgs) < 2:
        return None

    user_parts = []
    final_assistant = ""
    final_reasoning = ""
    for m in msgs:
        if not isinstance(m, dict):
            continue
        role = (m.get("role") or m.get("from") or "").lower()
        content = m.get("content") or m.get("value") or ""
        if isinstance(content, list):
            content = "\n".join(
                c.get("text", "") for c in content if isinstance(c, dict) and c.get("type") == "text"
            )
        if not isinstance(content, str):
            content = str(content)
        reasoning = m.get("reasoning_content") or m.get("reasoning") or ""
        if role in ("user", "human") and not user_parts and content.strip():
            user_parts.append(content.strip())
        elif role in ("assistant", "gpt", "model") and content.strip():
            final_assistant = content.strip()
            if isinstance(reasoning, str) and reasoning.strip():
                final_reasoning = reasoning.strip()

    if not user_parts or not final_assistant:
        return None
    return build_chat_example(user_parts[0], final_assistant, final_reasoning, source=source)


def load_2026_frontier_datasets():
    print(">>> [2/6] Streaming & curating pure-2026 frontier-distilled datasets...", flush=True)
    samples = []
    stats = {}

    # 1. aimar00/OpenFrontier-10K
    try:
        ds = load_dataset("aimar00/OpenFrontier-10K", split="train", streaming=True)
        count = 0
        for row in ds:
            if row.get("verified") is False:
                continue
            ex = build_chat_example(
                row.get("prompt", ""),
                row.get("solution", ""),
                row.get("reasoning", ""),
                source="OpenFrontier-10K",
            )
            if ex:
                samples.append(ex)
                count += 1
            if count >= 1000:
                break
        stats["aimar00/OpenFrontier-10K"] = count
        print(f"    + OpenFrontier-10K: {count} samples", flush=True)
    except Exception as e:
        print(f"    ! Skipped OpenFrontier-10K: {e}", flush=True)

    # 2. DSFFGFG456/fable-5-coding-and-debugging-traces
    try:
        ds = load_dataset("DSFFGFG456/fable-5-coding-and-debugging-traces", split="train", streaming=True)
        count = 0
        for row in ds:
            ex = extract_from_messages_list(row.get("messages"), source="Fable-5-Traces")
            if ex:
                samples.append(ex)
                count += 1
            if count >= 1000:
                break
        stats["DSFFGFG456/fable-5-coding-and-debugging-traces"] = count
        print(f"    + Claude Fable 5 Coding & Debugging Traces: {count} samples", flush=True)
    except Exception as e:
        print(f"    ! Skipped Fable-5 traces: {e}", flush=True)

    # 3. Jackrong/DeepSeek-V4.1-Flash-Nemotron-Competitive-Coding-Distill
    try:
        ds = load_dataset("Jackrong/DeepSeek-V4.1-Flash-Nemotron-Competitive-Coding-Distill", split="train", streaming=True)
        count = 0
        for row in ds:
            inp = row.get("input") or ""
            out = row.get("output") or ""
            if inp and out:
                reasoning = ""
                if "<think>" in out and "</think>" in out:
                    parts = out.split("</think>", 1)
                    reasoning = parts[0].replace("<think>", "").strip()
                    out = parts[1].strip()
                ex = build_chat_example(inp, out, reasoning, source="DeepSeek-V4.1-CompCode")
            else:
                ex = extract_from_messages_list(row.get("conversations"), source="DeepSeek-V4.1-CompCode")
            if ex:
                samples.append(ex)
                count += 1
            if count >= 700:
                break
        stats["Jackrong/DeepSeek-V4.1-Flash-Nemotron-Competitive-Coding-Distill"] = count
        print(f"    + DeepSeek-V4.1 Competitive Coding Distill: {count} samples", flush=True)
    except Exception as e:
        print(f"    ! Skipped DeepSeek-V4.1 Competitive Coding: {e}", flush=True)

    # 4. r0b0tlab/qwen3.8-max-glm5.2-kimi-k3-distillation
    for cfg, target in [("sft_code", 600), ("sft_k3_only", 300)]:
        try:
            ds = load_dataset("r0b0tlab/qwen3.8-max-glm5.2-kimi-k3-distillation", cfg, split="train", streaming=True)
            count = 0
            for row in ds:
                ex = extract_from_messages_list(row.get("messages_json") or row.get("messages"), source=f"MultiTeacher-{cfg}")
                if ex:
                    samples.append(ex)
                    count += 1
                if count >= target:
                    break
            stats[f"r0b0tlab/qwen3.8-max-glm5.2-kimi-k3-distillation:{cfg}"] = count
            print(f"    + Multi-Teacher GLM5.2/KimiK3/Qwen3.8 ({cfg}): {count} samples", flush=True)
        except Exception as e:
            print(f"    ! Skipped Multi-Teacher ({cfg}): {e}", flush=True)

    # 5. greghavens/kimi-k3-coding-and-debugging-traces
    try:
        ds = load_dataset("greghavens/kimi-k3-coding-and-debugging-traces", split="train", streaming=True)
        count = 0
        for row in ds:
            ex = extract_from_messages_list(row.get("messages"), source="Kimi-K3-Traces")
            if ex:
                samples.append(ex)
                count += 1
            if count >= 500:
                break
        stats["greghavens/kimi-k3-coding-and-debugging-traces"] = count
        print(f"    + Kimi K3 Coding & Debugging Traces: {count} samples", flush=True)
    except Exception as e:
        print(f"    ! Skipped Kimi K3 traces: {e}", flush=True)

    # 6. ccore/ThreeJS-3D-Scenes-v2
    try:
        ds = load_dataset("ccore/ThreeJS-3D-Scenes-v2", "default", split="train", streaming=True)
        count = 0
        for row in ds:
            ex = extract_from_messages_list(row.get("messages"), source="ThreeJS-3D-v2")
            if ex:
                samples.append(ex)
                count += 1
            if count >= 500:
                break
        stats["ccore/ThreeJS-3D-Scenes-v2"] = count
        print(f"    + ThreeJS 3D Scenes v2: {count} samples", flush=True)
    except Exception as e:
        print(f"    ! Skipped ThreeJS-3D-Scenes-v2: {e}", flush=True)

    # 7. glyphsoftware/opus-4.6-frontend-development
    try:
        ds = load_dataset("glyphsoftware/opus-4.6-frontend-development", split="train", streaming=True)
        count = 0
        for row in ds:
            prob = row.get("evolved_problem") or row.get("seed_problem") or ""
            sol = row.get("solution") or row.get("cot_response") or ""
            reas = row.get("reasoning") or ""
            ex = build_chat_example(prob, sol, reas, source="Frontend-UI-CoT")
            if ex:
                samples.append(ex)
                count += 1
            if count >= 400:
                break
        stats["glyphsoftware/opus-4.6-frontend-development"] = count
        print(f"    + Frontend / React / CSS Debugging CoT: {count} samples", flush=True)
    except Exception as e:
        print(f"    ! Skipped opus-4.6-frontend-development: {e}", flush=True)

    if len(samples) < 500:
        raise RuntimeError(f"Too few training samples loaded ({len(samples)}). Check network/HF access.")

    random.seed(SEED)
    random.shuffle(samples)
    print(f">>> Total curated pure-2026 samples: {len(samples)}", flush=True)
    return samples, stats


def load_model():
    print(f">>> [3/6] Loading {PRIMARY_MODEL} in 4-bit QLoRA via Unsloth FastVisionModel...", flush=True)
    chosen_model = PRIMARY_MODEL
    try:
        model, processor = FastVisionModel.from_pretrained(
            model_name=PRIMARY_MODEL,
            max_seq_length=MAX_SEQ_LENGTH,
            load_in_4bit=True,
            use_gradient_checkpointing="unsloth",
        )
    except Exception as e:
        print(f"    ! Could not load {PRIMARY_MODEL} ({e}). Falling back to {FALLBACK_MODEL}...", flush=True)
        gc.collect()
        torch.cuda.empty_cache()
        chosen_model = FALLBACK_MODEL
        model, processor = FastVisionModel.from_pretrained(
            model_name=FALLBACK_MODEL,
            max_seq_length=MAX_SEQ_LENGTH,
            load_in_4bit=True,
            use_gradient_checkpointing="unsloth",
        )

    model = FastVisionModel.get_peft_model(
        model,
        finetune_vision_layers=False,
        finetune_language_layers=True,
        finetune_attention_modules=True,
        finetune_mlp_modules=True,
        r=32,
        lora_alpha=32,
        lora_dropout=0,
        bias="none",
        random_state=SEED,
        use_rslora=False,
    )
    return model, processor, chosen_model


def main():
    t0 = time.time()
    samples, dataset_stats = load_2026_frontier_datasets()
    model, processor, chosen_model = load_model()
    tokenizer = getattr(processor, "tokenizer", processor)

    print(">>> [4/6] Formatting dataset with Gemma 4 chat template...", flush=True)
    formatted_texts = []
    for ex in samples:
        try:
            text = tokenizer.apply_chat_template(
                ex["messages"],
                tokenize=False,
                add_generation_prompt=False,
            )
            if text and len(text) > 50:
                formatted_texts.append({"text": text})
        except Exception:
            parts = [f"<|turn>{m['role']}\n{m['content']}<turn|>\n" for m in ex["messages"]]
            formatted_texts.append({"text": "".join(parts)})

    train_dataset = Dataset.from_list(formatted_texts)
    print(f"    Formatted {len(train_dataset)} training rows cleanly.", flush=True)

    print(f">>> [5/6] Starting PlusUltra V3 QLoRA Training ({MAX_STEPS} steps, ctx={MAX_SEQ_LENGTH})...", flush=True)
    FastVisionModel.for_training(model)

    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=train_dataset,
        dataset_text_field="text",
        max_seq_length=MAX_SEQ_LENGTH,
        packing=False,
        callbacks=[LiveLossCallback(start_time=t0)],
        args=SFTConfig(
            output_dir=CKPT_DIR,
            per_device_train_batch_size=1,
            gradient_accumulation_steps=8,
            warmup_steps=20,
            max_steps=MAX_STEPS,
            learning_rate=1.8e-4,
            fp16=not torch.cuda.is_bf16_supported(),
            bf16=torch.cuda.is_bf16_supported(),
            logging_steps=10,
            logging_first_step=True,
            optim="adamw_8bit",
            weight_decay=0.01,
            lr_scheduler_type="cosine",
            seed=SEED,
            save_strategy="steps",
            save_steps=100,
            save_total_limit=1,
            report_to="none",
            dataset_num_proc=1,
        ),
    )

    train_result = trainer.train()
    elapsed = time.time() - t0
    print(f">>> Training complete in {elapsed/3600:.2f} hours! Final loss: {train_result.training_loss:.4f}", flush=True)

    print(f">>> [6/6] Saving PlusUltra V3 LoRA adapter to {OUTPUT_DIR}...", flush=True)
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    model.save_pretrained(OUTPUT_DIR)
    processor.save_pretrained(OUTPUT_DIR)

    summary = {
        "model_name": "PlusUltra V3",
        "base_model": chosen_model,
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": round(elapsed, 1),
        "max_steps": MAX_STEPS,
        "max_seq_length": MAX_SEQ_LENGTH,
        "lora_r": 32,
        "training_loss": round(float(train_result.training_loss), 4),
        "total_samples": len(train_dataset),
        "dataset_breakdown": dataset_stats,
    }
    with open(os.path.join(OUTPUT_DIR, "training_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2), flush=True)

    try:
        print(">>> Running post-training coding smoke test...", flush=True)
        FastVisionModel.for_inference(model)
        test_msgs = [
            {"role": "system", "content": SYSTEM_DIRECT},
            {"role": "user", "content": "Write a concise Python function using asyncio to fetch multiple URLs with a semaphore concurrency limit of 5."},
        ]
        prompt = tokenizer.apply_chat_template(test_msgs, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(prompt, return_tensors="pt").to("cuda")
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=256, temperature=0.7, top_p=0.95)
        reply = tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        print(">>> Smoke test output:\n", reply[:800], flush=True)
    except Exception as e:
        print(f"    (Smoke test skipped: {e})", flush=True)

    print(">>> ALL DONE! PlusUltra V3 adapter is saved and ready for launch_v3_playground.py!", flush=True)


if __name__ == "__main__":
    main()
