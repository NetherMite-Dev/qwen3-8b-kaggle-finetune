#!/usr/bin/env python3
"""
PlusUltra V1 Live Chat Playground (Gradio 6.0 + Unsloth)
Loads your trained Qwen3-8B Coding & Reasoning LoRA adapter (qwen3-8b-super-coder-lora)
and launches a live public chat playground (Gradio share link) with streaming.
"""

import glob
import os
import subprocess
import sys
from threading import Thread

os.environ["CUDA_VISIBLE_DEVICES"] = "0"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["PYTHONUNBUFFERED"] = "1"


def ensure_deps():
    subprocess.run("pip install -q --upgrade unsloth unsloth_zoo gradio", shell=True, check=True)


def find_adapter_path():
    env_path = os.environ.get("PLUSULTRA_ADAPTER_PATH")
    if env_path and os.path.exists(env_path):
        return env_path

    candidates = [
        "/kaggle/working/qwen3-8b-super-coder-lora",
        "./qwen3-8b-super-coder-lora",
    ]
    candidates.extend(glob.glob("/kaggle/input/**/qwen3-8b-super-coder-lora", recursive=True))
    for path in candidates:
        if os.path.isdir(path) and os.path.exists(os.path.join(path, "adapter_config.json")):
            return path

    return os.environ.get("PLUSULTRA_HF_REPO", "NetherMite/qwen3-8b-super-coder-lora")


def main():
    ensure_deps()

    import gradio as gr
    from transformers import TextIteratorStreamer
    from unsloth import FastLanguageModel

    adapter_path = find_adapter_path()
    print(f"\n>>> Loading PlusUltra V1 from: {adapter_path}", flush=True)

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=adapter_path,
        max_seq_length=3072,
        dtype=None,
        load_in_4bit=True,
    )
    FastLanguageModel.for_inference(model)
    print(">>> PlusUltra V1 loaded and ready!", flush=True)

    def stream_chat(message, history, system_prompt, temperature, max_tokens):
        messages = [{"role": "system", "content": system_prompt}]
        for turn in history or []:
            if isinstance(turn, dict):
                role = turn.get("role", "user")
                content = turn.get("content", "")
                if isinstance(content, list):
                    content = " ".join(
                        p.get("text", "") if isinstance(p, dict) else str(p) for p in content
                    )
                messages.append({"role": role, "content": str(content)})
            elif isinstance(turn, (list, tuple)) and len(turn) == 2:
                if turn[0]:
                    messages.append({"role": "user", "content": str(turn[0])})
                if turn[1]:
                    messages.append({"role": "assistant", "content": str(turn[1])})
        messages.append({"role": "user", "content": str(message)})

        inputs = tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_tensors="pt",
        ).to("cuda")

        streamer = TextIteratorStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)
        gen_kwargs = dict(
            input_ids=inputs,
            streamer=streamer,
            max_new_tokens=int(max_tokens),
            temperature=max(float(temperature), 0.01),
            top_p=0.9,
            do_sample=float(temperature) > 0,
        )
        thread = Thread(target=model.generate, kwargs=gen_kwargs)
        thread.start()

        partial = ""
        for chunk in streamer:
            partial += chunk
            yield partial

    with gr.Blocks(title="PlusUltra V1 Live Playground") as demo:
        gr.Markdown(
            "# PlusUltra V1 — Live Coding & Reasoning Playground\n"
            f"Running your fine-tuned **Qwen3-8B QLoRA (`r=32`)** weights from `{adapter_path}`."
        )
        with gr.Accordion("Model Settings", open=False):
            sys_box = gr.Textbox(
                label="System Prompt",
                value="You are PlusUltra V1, an elite software engineer and step-by-step reasoning assistant. Write clean, production-grade code.",
                lines=2,
            )
            with gr.Row():
                temp_slider = gr.Slider(0.0, 1.2, value=0.6, step=0.1, label="Temperature")
                tok_slider = gr.Slider(128, 2048, value=768, step=128, label="Max New Tokens")

        gr.ChatInterface(
            fn=stream_chat,
            additional_inputs=[sys_box, temp_slider, tok_slider],
            examples=[
                ["Write an O(n log n) Python function for Longest Increasing Subsequence and explain the invariant."],
                ["Build a thread-safe LRU cache in Python from scratch without using functools.lru_cache."],
                ["Debug a subtle race condition in Python asyncio and show the cleanest fix."],
            ],
        )

    print(">>> Launching Gradio public share tunnel...", flush=True)
    demo.queue().launch(
        share=True,
        server_name="0.0.0.0",
        server_port=7860,
        theme=gr.themes.Soft(primary_hue="indigo", neutral_hue="slate"),
        ssr_mode=False,
        inbrowser=False,
        debug=True,
        quiet=False,
    )


if __name__ == "__main__":
    main()
