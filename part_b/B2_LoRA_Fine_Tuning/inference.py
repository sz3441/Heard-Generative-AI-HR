"""Apple Silicon-friendly LoRA inference for Heard's aspect classifier.

Replace part_b/B2_LoRA_Fine_Tuning/inference.py with this module for local
MPS/CPU testing. Uses the original SentimentPredictor API.
"""

import json
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel, PeftConfig


class SentimentPredictor:
    def __init__(self, adapter_path):
        self.device = torch.device(
            "mps" if torch.backends.mps.is_available() else "cpu"
        )
        print(f"[Heard] Selected device: {self.device}", flush=True)

        config = PeftConfig.from_pretrained(adapter_path)
        base_model_name = config.base_model_name_or_path
        print(f"[Heard] Base model: {base_model_name}", flush=True)

        self.tokenizer = AutoTokenizer.from_pretrained(adapter_path)
        print("[Heard] Tokenizer loaded", flush=True)

        # Float32 is a conservative choice for Apple Silicon/CPU. This is
        # inference-only; the existing LoRA adapter is not retrained.
        base_model = AutoModelForCausalLM.from_pretrained(
            base_model_name,
            dtype=torch.float32,
            low_cpu_mem_usage=True,
        )
        print("[Heard] Base model loaded on CPU", flush=True)

        self.model = PeftModel.from_pretrained(base_model, adapter_path)
        print("[Heard] LoRA adapter loaded", flush=True)
        self.model = self.model.to(self.device)
        self.model.eval()
        print(f"[Heard] Model ready on {self.device}", flush=True)

    def predict(self, aspect, review):
        messages = [
            {
                "role": "system",
                "content": (
                    "Analyze the employee review and determine the sentiment "
                    "for the specified aspect. Choose one of: positive, "
                    "neutral, negative. Return only a JSON object."
                ),
            },
            {"role": "user", "content": f"Aspect: {aspect}\nReview: {review}"},
        ]
        prompt = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        print("[Heard] Generating sentiment prediction...", flush=True)
        with torch.inference_mode():
            output = self.model.generate(
                **inputs,
                max_new_tokens=30,
                do_sample=False,
                pad_token_id=self.tokenizer.eos_token_id,
            )
        generated_tokens = output[0][inputs["input_ids"].shape[1]:]
        raw = self.tokenizer.decode(
            generated_tokens, skip_special_tokens=True
        ).strip()
        print(f"[Heard] Raw model output: {raw}", flush=True)
        try:
            result = json.loads(raw)
            if result.get("sentiment") in {"positive", "neutral", "negative"}:
                return result
        except json.JSONDecodeError:
            pass
        return {"sentiment": None, "raw_output": raw}
