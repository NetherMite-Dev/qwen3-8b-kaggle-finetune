"""
PlusUltra V3 Multimodal Live Chat Playground (Gradio 6.0 + Cloudflare Quick Tunnel)
Features:
  - Auto-loads PlusUltra V3 Gemma 4 12B LoRA adapter from /kaggle/input or /kaggle/working
  - Dynamic live current-date injection into system prompt on every turn (fixes 2023 date bug!)
  - Native multimodal image upload (code screenshots, error logs, UI mockups, diagrams)
  - Built-in Thinking Mode toggle (<|think|> / <|channel>thought ... <channel|>)
  - Reliable Cloudflare Quick Tunnel (trycloudflare.com) — zero Gradio frpc hangs on Kaggle!
"""

import os
import re
import sys
import glob
import time
import shutil
import threading
import subprocess
from datetime import datetime

os.environ["HF_HOME"] = "/tmp/hf_cache"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")


def ensure_deps():
    print(">>> Installing/checking Unsloth, Gradio, and Pillow...")
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q", "unsloth", "gradio", "pillow", "accelerate", "bitsandbytes"],
        check=False,
    )
    if not shutil.which("cloudflared"):
        print(">>> Installing cloudflared for Cloudflare Quick Tunnel...")
        subprocess.run(
            "curl -fsSL https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64 "
            "-o /usr/local/bin/cloudflared && chmod +x /usr/local/bin/cloudflared",
            shell=True,
            check=False,
        )


ensure_deps()

import torch
import gradio as gr
from PIL import Image
from unsloth import FastVisionModel


def find_adapter_dir():
    search_patterns = [
        "/kaggle/input/**/plusultra-v3-gemma4-12b-lora",
        "/kaggle/working/plusultra-v3-gemma4-12b-lora",
        "/kaggle/input/**/adapter_config.json",
        "/kaggle/working/**/adapter_config.json",
    ]
    for pat in search_patterns:
        matches = glob.glob(pat, recursive=True)
        for m in matches:
            d = os.path.dirname(m) if m.endswith(".json") else m
            if os.path.exists(os.path.join(d, "adapter_config.json")):
                return d
    return None


ADAPTER_DIR = find_adapter_dir()
MODEL_SOURCE = ADAPTER_DIR if ADAPTER_DIR else "unsloth/gemma-4-12b-it"
print(f">>> Loading PlusUltra V3 from: {MODEL_SOURCE}")

model, processor = FastVisionModel.from_pretrained(
    model_name=MODEL_SOURCE,
    load_in_4bit=True,
)
FastVisionModel.for_inference(model)
tokenizer = getattr(processor, "tokenizer", processor)
print(">>> PlusUltra V3 loaded and ready!")


def parse_gemma4_thought(raw_text: str):
    """Extract Gemma 4 <|channel>thought ... <channel|> block cleanly."""
    match = re.search(r"<\|channel>thought\s*(.*?)\s*<channel\|>(.*)", raw_text, flags=re.DOTALL)
    if match:
        thought = match.group(1).strip()
        answer = match.group(2).strip()
        if thought:
            return f"<details><summary>💭 Reasoning Trace</summary>\n\n{thought}\n\n</details>\n\n{answer}"
        return answer
    return raw_text.replace("<|channel>thought", "").replace("<channel|>", "").strip()


def respond(message, image, history, thinking_mode, temperature, max_new_tokens):
    if not message and image is None:
        return history, ""

    history = history or []
    today_str = datetime.now().strftime("%A, %B %d, %Y")
    think_prefix = "<|think|>\n" if thinking_mode else ""
    system_prompt = (
        f"{think_prefix}"
        f"You are PlusUltra V3, a high-performance multimodal coding, debugging, and AI engineering assistant. "
        f"Today's current date is {today_str}. Always use this live date when asked about today or current time. "
        f"Write clean, complete, working code."
    )

    # Build multi-turn messages (Gemma 4 rule: never feed prior thought blocks back into history)
    chat_msgs = [{"role": "system", "content": [{"type": "text", "text": system_prompt}]}]
    for turn in history[-6:]:
        role = turn.get("role")
        content = turn.get("content", "")
        if isinstance(content, str):
            # Strip collapsible thought HTML from prior assistant turns
            cleaned = re.sub(r"<details>.*?</details>\s*", "", content, flags=re.DOTALL).strip()
            chat_msgs.append({"role": role, "content": [{"type": "text", "text": cleaned}]})

    # Gemma 4 modality order: place IMAGE before TEXT
    user_content = []
    pil_images = []
    if image is not None:
        pil_img = image if isinstance(image, Image.Image) else Image.fromarray(image)
        pil_img = pil_img.convert("RGB")
        user_content.append({"type": "image"})
        pil_images.append(pil_img)
    user_content.append({"type": "text", "text": message or "Analyze this image and write the code or explanation."})
    chat_msgs.append({"role": "user", "content": user_content})

    prompt_text = processor.apply_chat_template(chat_msgs, tokenize=False, add_generation_prompt=True)

    if pil_images:
        inputs = processor(images=pil_images, text=prompt_text, return_tensors="pt").to("cuda")
    else:
        inputs = tokenizer(prompt_text, return_tensors="pt").to("cuda")

    input_len = inputs["input_ids"].shape[1]
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=int(max_new_tokens),
            temperature=float(temperature),
            top_p=0.95,
            top_k=64,
            do_sample=float(temperature) > 0.05,
        )

    decoded = tokenizer.decode(outputs[0][input_len:], skip_special_tokens=False)
    for stop_tok in ["<turn|>", "<eos>", "<end_of_turn>"]:
        if stop_tok in decoded:
            decoded = decoded.split(stop_tok)[0]

    formatted_reply = parse_gemma4_thought(decoded)
    user_display = f"[🖼️ Image attached]\n{message}" if image is not None else message
    history.append({"role": "user", "content": user_display})
    history.append({"role": "assistant", "content": formatted_reply})
    return history, ""


def start_cloudflare_tunnel(port=7860):
    time.sleep(3)
    proc = subprocess.Popen(
        ["cloudflared", "tunnel", "--url", f"http://127.0.0.1:{port}"],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    for line in proc.stdout:
        match = re.search(r"https://[a-zA-Z0-9-]+\.trycloudflare\.com", line)
        if match:
            url = match.group(0)
            print("\n" + "=" * 70)
            print(f"🚀 PLUSULTRA V3 LIVE PLAYGROUND URL: {url}")
            print("=" * 70 + "\n", flush=True)


with gr.Blocks(title="PlusUltra V3 — Multimodal Coding & Reasoning Playground") as demo:
    gr.Markdown(
        f"# ⚡ PlusUltra V3 — Multimodal Coding & Reasoning Playground\n"
        f"**Model:** `{os.path.basename(MODEL_SOURCE)}` · **Live Date Grounding:** `{datetime.now().strftime('%B %d, %Y')}` · **Vision + Thinking Mode Enabled**"
    )
    chatbot = gr.Chatbot(height=500, label="PlusUltra V3")
    with gr.Row():
        msg = gr.Textbox(placeholder="Ask a hard coding, Three.js, Python agent, or debugging question...", scale=4, label="Prompt")
        img = gr.Image(type="pil", label="Optional Image (Code Screenshot / UI Design / Diagram)", scale=2, height=140)
    with gr.Row():
        thinking = gr.Checkbox(value=True, label="Thinking Mode (<|think|>)")
        temp = gr.Slider(0.0, 1.2, value=0.7, step=0.05, label="Temperature")
        max_toks = gr.Slider(256, 2048, value=1024, step=128, label="Max Tokens")
        send_btn = gr.Button("Send ⚡", variant="primary")
        clear_btn = gr.Button("Clear")

    send_btn.click(respond, [msg, img, chatbot, thinking, temp, max_toks], [chatbot, msg])
    msg.submit(respond, [msg, img, chatbot, thinking, temp, max_toks], [chatbot, msg])
    clear_btn.click(lambda: ([], None, ""), None, [chatbot, img, msg])


if __name__ == "__main__":
    threading.Thread(target=start_cloudflare_tunnel, args=(7860,), daemon=True).start()
    demo.launch(
        server_name="127.0.0.1",
        server_port=7860,
        share=False,
        ssr_mode=False,
        theme=gr.themes.Soft(primary_hue="indigo", neutral_hue="slate"),
    )
