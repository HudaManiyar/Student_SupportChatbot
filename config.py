"""All settings in one place."""
from pathlib import Path

ROOT = Path(__file__).parent
KB_DIR = ROOT / "data" / "knowledge_base"
EVAL_FILE = ROOT / "data" / "eval" / "qa_eval.json"
ADAPTER_DIR = ROOT / "adapters" / "qwen-helpdesk-lora"   # PEFT / LoRA output
LOG_FILE = ROOT / "logs" / "requests.jsonl"
FEEDBACK_FILE = ROOT / "logs" / "feedback.jsonl"
RESULTS_DIR = ROOT / "results"

# Models
LLM_NAME = "Qwen/Qwen2.5-0.5B-Instruct"                  # small model that runs on a laptop CPU
EMBED_NAME = "sentence-transformers/all-MiniLM-L6-v2"

# Retrieval
TOP_K = 2               # passages given to the LLM
MIN_SCORE = 0.30        # below this, the question is treated as off-topic (Model 3)

# Generation
MAX_NEW_TOKENS = 110    # short answers = faster answers on CPU
CPU_THREADS = 4

SYSTEM_PROMPT = ("You are the CHRIST University student helpdesk assistant. "
                 "Answer briefly and clearly in 1-3 sentences.")
RAG_INSTRUCTION = ("Answer the question using ONLY the context below. "
                   "If the context does not contain the answer, say you don't know.")
REFUSAL = ("Sorry, I can only help with CHRIST University student questions "
           "(attendance, exams, fees, library, hostel, certificates, placements, IT and support).")
