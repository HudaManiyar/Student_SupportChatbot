"""Loads Qwen once. The LoRA adapter (PEFT) is attached on top and can be switched on/off,
so Models 1 and 2 use the plain base model and Model 3 uses the fine-tuned one,
without loading the model twice (important on an 8 GB laptop)."""
import threading

import config


class LLM:
    def __init__(self, load_adapter=True):
        # heavy imports happen here (not at module level) so Streamlit never imports
        # torch from two threads at once, which can crash on Windows
        import torch
        from transformers import (AutoModelForCausalLM, AutoTokenizer, StoppingCriteria,
                                  StoppingCriteriaList, TextIteratorStreamer)
        torch.set_num_threads(config.CPU_THREADS)
        self.torch, self.Streamer = torch, TextIteratorStreamer

        class StopOnEvent(StoppingCriteria):
            """Ends generation as soon as the Stop button sets the event."""
            def __init__(self, event):
                self.event = event

            def __call__(self, input_ids, scores, **kwargs):
                return torch.full((input_ids.shape[0],), self.event.is_set(),
                                  dtype=torch.bool, device=input_ids.device)
        self.stop_criteria = lambda event: StoppingCriteriaList([StopOnEvent(event)])
        self._stop_event = threading.Event()

        self.tok = AutoTokenizer.from_pretrained(config.LLM_NAME)
        self.model = AutoModelForCausalLM.from_pretrained(config.LLM_NAME, dtype=torch.float32)
        self.has_adapter = False
        if load_adapter and (config.ADAPTER_DIR / "adapter_config.json").exists():
            from peft import PeftModel
            self.model = PeftModel.from_pretrained(self.model, str(config.ADAPTER_DIR))
            self.has_adapter = True
        self.model.eval()
        self._lock = threading.Lock()        # one generation at a time

    def stream(self, user_msg, use_adapter=False):
        """Yields the answer piece by piece (so the UI shows text as it is written)."""
        msgs = [{"role": "system", "content": config.SYSTEM_PROMPT},
                {"role": "user", "content": user_msg}]
        inputs = self.tok.apply_chat_template(msgs, add_generation_prompt=True,
                                              return_tensors="pt", return_dict=True)
        streamer = self.Streamer(self.tok, skip_prompt=True, skip_special_tokens=True)
        self.stop()                          # an unfinished earlier answer is stopped first
        self._stop_event = event = threading.Event()
        kwargs = dict(**inputs, streamer=streamer, max_new_tokens=config.MAX_NEW_TOKENS,
                      stopping_criteria=self.stop_criteria(event),
                      do_sample=False, repetition_penalty=1.1,
                      temperature=None, top_p=None, top_k=None)

        def run():
            with self._lock, self.torch.no_grad():
                if self.has_adapter and not use_adapter:
                    with self.model.disable_adapter():      # plain base model
                        self.model.generate(**kwargs)
                else:
                    self.model.generate(**kwargs)

        threading.Thread(target=run, daemon=True).start()
        yield from streamer

    def stop(self):
        """Stop button: the model stops after the next word it writes."""
        self._stop_event.set()

    def generate(self, user_msg, use_adapter=False):
        return "".join(self.stream(user_msg, use_adapter)).strip()
