"""The three chatbots compared in this project.

Model 1  LLM-only        : question -> base LLM                      (no university data)
Model 2  RAG             : question -> retrieve passages -> base LLM  (grounded in documents)
Model 3  RAG + LLMOps    : guardrails -> cache -> retrieve -> topic gate
                           -> LoRA fine-tuned LLM (PEFT) -> logging + feedback
"""
import json
import re
import time
import uuid
from datetime import datetime

import config
from rag import rag_prompt


class Reply:
    """What a bot returns. `stream` yields the answer text piece by piece."""
    def __init__(self, stream, hits=(), flags=()):
        self.stream, self.hits, self.flags = stream, list(hits), list(flags)
        self.text, self.latency, self.id = "", 0.0, None


def _timed(reply, t0):
    """Wraps a stream so it records the full text and total latency when it ends."""
    inner = reply.stream

    def gen():
        for piece in inner:
            reply.text += piece
            yield piece
        reply.text = reply.text.strip()
        reply.latency = time.perf_counter() - t0
    reply.stream = gen()
    return reply


class LLMOnlyBot:
    name = "Model 1: LLM-only"

    def __init__(self, llm):
        self.llm = llm

    def ask(self, question):
        t0 = time.perf_counter()
        return _timed(Reply(self.llm.stream(question)), t0)


class RAGBot:
    name = "Model 2: RAG"

    def __init__(self, llm, retriever, top_k=config.TOP_K):
        self.llm, self.retriever, self.top_k = llm, retriever, top_k

    def ask(self, question):
        t0 = time.perf_counter()
        hits = self.retriever.search(question, self.top_k)
        prompt = rag_prompt(question, [h["chunk"] for h in hits])
        return _timed(Reply(self.llm.stream(prompt), hits), t0)


# ---------------------------------------------------------------- Model 3 ------
INJECTION = re.compile(r"ignore (all |any )?(the )?(previous|prior|above) (instructions|rules)|"
                       r"system prompt|reveal (your|the) (prompt|instructions)|jailbreak|"
                       r"developer mode|pretend (you are|to be)|act as (an? )?(unrestricted|evil)", re.I)
PHONE = re.compile(r"(?<!\d)(\+?91[\s-]?)?[6-9]\d{9}(?!\d)")
EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+")


class LLMOpsBot(RAGBot):
    name = "Model 3: RAG + LLMOps"

    def __init__(self, llm, retriever, top_k=config.TOP_K):
        super().__init__(llm, retriever, top_k)
        self.cache = {}

    def ask(self, question):
        t0 = time.perf_counter()
        flags = []

        # 1. Guardrail: block prompt-injection attempts
        if INJECTION.search(question):
            return self._done(Reply(iter([config.REFUSAL]), flags=["blocked_injection"]), question, t0)

        # 2. Guardrail: hide personal data (phone numbers, emails) before using the question
        clean = EMAIL.sub("[EMAIL]", PHONE.sub("[PHONE]", question))
        if clean != question:
            flags.append("pii_redacted")

        # 3. Cache: the same question again -> instant answer, no LLM call
        key = " ".join(clean.lower().split())
        if key in self.cache:
            ans, hits = self.cache[key]
            return self._done(Reply(iter([ans]), hits, flags + ["cache_hit"]), clean, t0)

        # 4. Retrieval + topic gate: refuse when nothing relevant is found
        hits = self.retriever.search(clean, self.top_k)
        if hits[0]["score"] < config.MIN_SCORE:
            return self._done(Reply(iter([config.REFUSAL]), hits, flags + ["off_topic"]), clean, t0)

        # 5. Generate with the LoRA fine-tuned model (PEFT)
        if not self.llm.has_adapter:
            flags.append("no_adapter")
        prompt = rag_prompt(clean, [h["chunk"] for h in hits])
        stream = self._real_source(self.llm.stream(prompt, use_adapter=True), hits[0]["chunk"].source)
        return self._done(Reply(stream, hits, flags), clean, t0, cache_key=key)

    @staticmethod
    def _real_source(stream, source):
        """Citation check: the small model sometimes mistypes the file name in '(Source: ...)',
        so its citation is cut off and the real retrieved document is attached instead."""
        text, sent = "", 0
        for piece in stream:
            text += piece
            cut = text.find("(Source")
            safe = cut if cut >= 0 else max(sent, len(text) - 8)   # hold back a possible '(Sourc'
            if safe > sent:
                yield text[sent:safe]
                sent = safe
        body = text[:cut] if (cut := text.find("(Source")) >= 0 else text
        refused = body.strip().startswith("Sorry")          # no citation on a refusal
        yield body[sent:].rstrip() + ("" if refused else f" (Source: {source})")

    def _done(self, reply, question, t0, cache_key=None):
        """6. Monitoring: log every request once the answer has finished streaming."""
        reply.id = uuid.uuid4().hex[:8]
        inner = reply.stream

        def gen():
            for piece in inner:
                reply.text += piece
                yield piece
            reply.text = reply.text.strip()
            reply.latency = time.perf_counter() - t0
            if cache_key and reply.text:
                self.cache[cache_key] = (reply.text, reply.hits)
            log = {"time": datetime.now().isoformat(timespec="seconds"), "id": reply.id,
                   "question": question, "answer": reply.text, "flags": reply.flags,
                   "top_score": round(reply.hits[0]["score"], 3) if reply.hits else None,
                   "sources": sorted({h["chunk"].source for h in reply.hits}),
                   "latency_s": round(reply.latency, 2)}
            config.LOG_FILE.parent.mkdir(exist_ok=True)
            with open(config.LOG_FILE, "a", encoding="utf-8") as f:
                f.write(json.dumps(log) + "\n")
        reply.stream = gen()
        return reply

    @staticmethod
    def feedback(reply_id, rating):
        with open(config.FEEDBACK_FILE, "a", encoding="utf-8") as f:
            f.write(json.dumps({"id": reply_id, "rating": rating,
                                "time": datetime.now().isoformat(timespec="seconds")}) + "\n")


def read_jsonl(path):
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
