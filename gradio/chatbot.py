from transformers import AutoModelForCausalLM, AutoTokenizer
import gradio as gr
from transformers import TextIteratorStreamer
import threading
import torch

MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"
# MODEL_NAME = "microsoft/Phi-3-mini-4k-instruct"
device = "cuda" if torch.cuda.is_available() else "cpu"
MAX_CHAT_HISTORY = 10
MAX_NEW_TOKENS = 1000

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    torch_dtype=torch.float16,  # ← was `dtype`, correct param is `torch_dtype`
    device_map="auto"
)


def normalize_content(content):
    """Flatten Gradio 6.x list-of-blocks content into a plain string."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return " ".join(
            block["text"]
            for block in content
            if isinstance(block, dict) and block.get("type") == "text"
        )
    return str(content)


def generate_response(message, history):
    messages = [
        {"role": "system", "content": "You are a helpful assistant."}
    ]

    for item in history[-MAX_CHAT_HISTORY:]:
        messages.append({
            "role": item["role"],
            "content": normalize_content(item["content"])  # ← normalize here
        })

    messages.append({
        "role": "user",
        "content": normalize_content(message)  # ← normalize current message too
    })

    prompt = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )

    inputs = tokenizer(prompt, return_tensors="pt").to(device)

    streamer = TextIteratorStreamer(
        tokenizer, skip_prompt=True,
        skip_special_tokens=True
    )

    generation_kwargs = dict(
        **inputs,
        streamer=streamer,
        max_new_tokens=MAX_NEW_TOKENS,
        pad_token_id=tokenizer.eos_token_id
    )

    thread = threading.Thread(target=model.generate, kwargs=generation_kwargs)
    thread.start()

    output = []
    for token in streamer:
        output.append(token)
        yield ''.join(output)


demo = gr.ChatInterface(
    fn=generate_response,
    title="Your Personal Chat Assistant",
    description="Interactive chat. Ask questions, and I will try to answer them!",
    examples=[
        "How to cook a perfect steak?",
        "What are the benefits of meditation?",
        "Can you recommend a good book on machine learning?"
    ]
)

demo.launch(share=True)