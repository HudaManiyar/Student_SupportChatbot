---
base_model: Qwen/Qwen2.5-0.5B-Instruct
library_name: peft
pipeline_tag: text-generation
tags:
- base_model:adapter:Qwen/Qwen2.5-0.5B-Instruct
- lora
- transformers
---

# Student helpdesk LoRA adapter

LoRA adapter for Qwen2.5-0.5B-Instruct, used by Model 3 of the Student Support Chatbot.
It teaches the model to answer briefly from retrieved helpdesk passages and to refuse questions
the passages don't cover.

* LoRA rank 8, alpha 16, dropout 0.05, on q_proj, k_proj, v_proj, o_proj
* 1,081,344 trainable parameters (0.22% of 495M)
* 110 training examples made from the project's sample knowledge base, 2 epochs, lr 2e-4
* Trained on a laptop CPU in 34 minutes with `train_lora.py`

Load it with:

```python
from transformers import AutoModelForCausalLM
from peft import PeftModel

base = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct")
model = PeftModel.from_pretrained(base, "adapters/qwen-helpdesk-lora")
```

The training data is a small sample written for a course project, not official university
information.
