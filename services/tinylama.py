import logging
from typing import List

from transformers import AutoModelForCausalLM, AutoTokenizer
import torch

logger = logging.getLogger(__name__)


class TinyLlamaService:
    """Load TinyLLaMA and generate answers from provided context."""

    def __init__(self, model_name: str = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"):
        self.model_name = model_name
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tokenizer = None
        self.model = None
        self._load_model()

    def _load_model(self) -> None:
        try:
            logger.info(f"Loading TinyLLaMA model: {self.model_name}")
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_name, use_fast=True)
            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_name,
                torch_dtype=torch.float16 if self.device == "cuda" else torch.float32,
                device_map="auto" if self.device == "cuda" else None,
            )
            if self.device == "cpu":
                self.model = self.model.to(self.device)
            logger.info("TinyLLaMA loaded successfully")
        except Exception as exc:
            logger.error(f"Failed to load TinyLLaMA: {exc}")
            raise

    def build_prompt(self, query: str, contexts: List[str]) -> str:
        context_text = "\n\n".join([f"[Context {i+1}]\n{c}" for i, c in enumerate(contexts)])
        system = (
            "You are a helpful assistant. Answer the user's question using the provided context. "
            "If the answer is not in the context, say you don't know."
        )
        prompt = (
            f"<s>[SYSTEM]\n{system}\n\n"
            f"[CONTEXT]\n{context_text}\n\n"
            f"[USER]\n{query}\n\n[ASSISTANT]"
        )
        return prompt

    def generate(self, query: str, contexts: List[str], max_new_tokens: int = 256) -> str:
        prompt = self.build_prompt(query, contexts)
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)

        with torch.no_grad():
            output_ids = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=True,
                temperature=0.7,
                top_p=0.9,
                eos_token_id=self.tokenizer.eos_token_id,
            )

        text = self.tokenizer.decode(output_ids[0], skip_special_tokens=True)
        # Return only assistant part if possible
        if "[ASSISTANT]" in text:
            text = text.split("[ASSISTANT]")[-1].strip()
        return text.strip()






