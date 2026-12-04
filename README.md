# Student Support Chatbot: LLM vs RAG vs RAG + LLMOps (LoRA)

A student helpdesk chatbot for CHRIST University, built three ways and compared side by side:
a plain language model, a retrieval-augmented (RAG) chatbot, and a RAG chatbot wrapped in
LLMOps with a LoRA fine-tuned model (PEFT). Everything runs locally on a laptop CPU, with no GPU
and no paid API.

![Demo: one question answered by all three chatbots](assets/demo.gif)

<!-- Demo video: when editing this file on github.com, drag demo_linkedin.mp4 onto the line below. -->

## Results

Evaluated on 31 labelled questions (27 answerable, 4 that should be refused: off-topic,
unanswerable and prompt injection).

| Model | Answer accuracy | Correct refusals | Right source retrieved | Avg. latency |
|---|---:|---:|---:|---:|
| 1. LLM only | 7.4% | 0% | n/a | 11.2 s |
| 2. RAG | 63.0% | 75% | 96.3% | 6.2 s |
| 3. RAG + LLMOps + LoRA | **92.6%** | **100%** | 96.3% | 7.4 s |

![Model comparison chart](results/comparison.png)

**What this shows**

* **A plain LLM is not usable for this.** Without university data, the model invents details
  (for example, it placed the campus in Melbourne, Australia).
* **RAG fixes most of that, but not all.** It retrieves the right document 96% of the time, yet a
  0.5B model still misreads it in about a third of answers.
* **Fine-tuning plus LLMOps closes the gap.** The LoRA adapter teaches the model to answer from the
  retrieved text and to refuse when it can't; the guardrails catch unsafe and off-topic requests
  before they reach the model.

## The three models

| Model | Pipeline |
|---|---|
| **1. LLM only** | question → Qwen2.5-0.5B-Instruct → answer |
| **2. RAG** | question → retrieve top 2 document sections (MiniLM embeddings + FAISS) → Qwen answers from them |
| **3. RAG + LLMOps** | prompt-injection guardrail → phone/email redaction → cache → retrieve → off-topic gate → **LoRA fine-tuned Qwen** → source citation → logging and user feedback |

All three use the same base model, loaded once. Model 3 switches the LoRA adapter on; Models 1
and 2 switch it off, so the comparison is fair.

## PEFT: LoRA fine-tuning (Model 3)

| | |
|---|---|
| Base model | Qwen/Qwen2.5-0.5B-Instruct (495M parameters, frozen) |
| Trained parameters | 1.08M (0.22%), LoRA rank 8, alpha 16, on q/k/v/o projections |
| Training data | 110 examples made from the knowledge base (answer from context, refuse off-topic) |
| Training | 2 epochs, AdamW, lr 2e-4, loss only on answer tokens |
| Time and size | 34 minutes on a laptop CPU, 4 MB adapter |

The trained adapter is included in `adapters/qwen-helpdesk-lora/`, so you can run the app without
training it again.

## App

A Streamlit app with four tabs:

* **Chat**: talk to any of the three models, with sources, latency and thumbs up/down feedback.
* **Compare models**: one question, three answers side by side.
* **Monitoring**: Model 3 request log, latency, cache hits, blocked requests and feedback.
* **How it works**: pipelines, LoRA training curve and evaluation results.

Example questions in the sidebar run in whichever tab is open, and answers can be stopped mid-way.

## Run it

Requires Python 3.10+ (tested on 3.14, Windows 11, Intel i5 with 8 GB RAM, CPU only).

```powershell
git clone https://github.com/HudaManiyar/Student_SupportChatbot.git
cd Student_SupportChatbot
python -m venv .venv
.venv\Scripts\Activate.ps1          # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt

streamlit run app.py                 # opens http://localhost:8501
```

The first run downloads Qwen2.5-0.5B-Instruct (about 1 GB) and all-MiniLM-L6-v2 (about 90 MB)
from Hugging Face. Loading takes about a minute; answers take 5 to 15 seconds on a CPU.

Optional:

```powershell
python train_lora.py                 # retrain the LoRA adapter (about 35 min on CPU)
python evaluate.py                   # full evaluation, about 30-45 min
python evaluate.py --limit 6         # quick check
```

## Project structure

```
app.py                Streamlit UI
config.py             all settings (models, top-k, thresholds, prompts)
rag.py                load documents, split by heading, embed, FAISS search
llm.py                loads Qwen once; LoRA adapter on/off; streaming with stop
models.py             Model 1, Model 2, Model 3 (guardrails, cache, logging)
train_lora.py         PEFT / LoRA fine-tuning
evaluate.py           scores all three models, writes results/
data/knowledge_base/  11 helpdesk documents (sample data)
data/eval/            31 labelled test questions
adapters/             trained LoRA adapter
results/              evaluation tables, chart, training loss
```

## Notes

* The knowledge base is a small, curated **sample** written for this project. It is not official
  university information; check official sources before relying on any answer.
* Training questions are generated from document headings, so they are different from the test
  questions.
* Model 3 logs each request to `logs/requests.jsonl` and feedback to `logs/feedback.jsonl`
  (both created when the app runs; not stored in the repo).

---

Built by Huda Maniyar as an MLOps project at CHRIST (Deemed to be University).
