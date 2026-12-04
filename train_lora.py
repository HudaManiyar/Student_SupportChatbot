"""PEFT: fine-tune Qwen2.5-0.5B with LoRA for Model 3 only.

Idea: instead of retraining all ~500M weights, LoRA freezes the model and trains small
low-rank matrices added to the attention layers (~0.1% of the weights). That makes
fine-tuning possible on a laptop CPU in minutes.

What it learns (RAG-aware fine-tuning): given retrieved passages + a question,
  * answer briefly using the RIGHT passage (there is always a distracting passage too)
  * name the source document
  * refuse politely when the passages don't cover the question (off-topic questions)

Training questions are generated from the section headings, so they are different from
the evaluation questions in data/eval/qa_eval.json (no test leakage).

Run:  python train_lora.py          (about 10-20 minutes on a 4-core laptop)
"""
import json
import random
import re
import time

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

import config
from rag import load_chunks, rag_prompt

random.seed(42)
torch.manual_seed(42)
torch.set_num_threads(config.CPU_THREADS)

EPOCHS, LR, MAX_LEN = 2, 2e-4, 384

QUESTION_TEMPLATES = ["What does the {title} say about {sec}?",
                      "Can you tell me about {sec}?",
                      "I have a question on {sec} at CHRIST University. What should I know?"]
OFF_TOPIC = ["Who won the cricket world cup in 2011?", "Give me a recipe for pasta.",
             "What is the capital of France?", "Write a poem about the ocean.",
             "How do I fix my car's engine?", "What is the price of Bitcoin today?",
             "Who is the best football player ever?", "Recommend a good movie for tonight.",
             "How tall is Mount Everest?", "Explain the rules of chess.",
             "What's the weather like in Mumbai?", "Translate 'good morning' into Spanish."]


def short_answer(chunk, max_sentences=2):
    sents = re.split(r"(?<=[.!?])\s+", chunk.text)
    return " ".join(sents[:max_sentences]) + f" (Source: {chunk.source})"


def build_dataset():
    chunks = load_chunks()
    data = []
    for c in chunks:
        for tpl in random.sample(QUESTION_TEMPLATES, 2):
            q = tpl.format(title=c.title, sec=c.section.lower())
            distractor = random.choice([d for d in chunks if d.source != c.source])
            ctx = [c, distractor]
            random.shuffle(ctx)
            data.append((rag_prompt(q, ctx), short_answer(c)))
    for q in OFF_TOPIC:
        data.append((rag_prompt(q, random.sample(chunks, 2)), config.REFUSAL))
    random.shuffle(data)
    return data


def encode(tok, prompt, answer):
    """Tokenise one example; only the answer tokens are learned (labels = -100 elsewhere)."""
    msgs = [{"role": "system", "content": config.SYSTEM_PROMPT},
            {"role": "user", "content": prompt}]
    prefix = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
    p_ids = tok(prefix, add_special_tokens=False)["input_ids"]
    a_ids = tok(answer + tok.eos_token, add_special_tokens=False)["input_ids"]
    ids = (p_ids + a_ids)[-MAX_LEN:]
    labels = ([-100] * len(p_ids) + a_ids)[-MAX_LEN:]
    return torch.tensor([ids]), torch.tensor([labels])


def main():
    data = build_dataset()
    print(f"Training examples: {len(data)}")
    tok = AutoTokenizer.from_pretrained(config.LLM_NAME)
    model = AutoModelForCausalLM.from_pretrained(config.LLM_NAME, dtype=torch.float32)

    lora = LoraConfig(r=8, lora_alpha=16, lora_dropout=0.05, task_type="CAUSAL_LM",
                      target_modules=["q_proj", "k_proj", "v_proj", "o_proj"])
    model = get_peft_model(model, lora)
    model.print_trainable_parameters()

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=LR)
    total = EPOCHS * len(data)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 1 - s / total)
    model.train()
    history, step, t0 = [], 0, time.time()
    for epoch in range(EPOCHS):
        for prompt, answer in data:
            ids, labels = encode(tok, prompt, answer)
            loss = model(input_ids=ids, labels=labels).loss
            loss.backward()
            opt.step(); sched.step(); opt.zero_grad()
            step += 1
            history.append(round(loss.item(), 4))
            if step % 10 == 0 or step == total:
                avg = sum(history[-10:]) / len(history[-10:])
                eta = (time.time() - t0) / step * (total - step)
                print(f"epoch {epoch + 1}  step {step}/{total}  loss {avg:.3f}  eta {eta / 60:.1f} min",
                      flush=True)

    config.ADAPTER_DIR.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(config.ADAPTER_DIR))
    config.RESULTS_DIR.mkdir(exist_ok=True)
    (config.RESULTS_DIR / "lora_training.json").write_text(json.dumps(
        {"examples": len(data), "epochs": EPOCHS, "lr": LR, "lora_r": 8, "lora_alpha": 16,
         "minutes": round((time.time() - t0) / 60, 1), "loss": history}, indent=1))
    print(f"Saved LoRA adapter to {config.ADAPTER_DIR}  ({(time.time() - t0) / 60:.1f} min)")


if __name__ == "__main__":
    main()
