import torch
from transformers import pipeline

class RewriteModel:
    def __init__(self):
        self.model = None
    
    def _load(self):
        if self.model is None:
            self.model = pipeline(
                "text2text-generation",
                model="pszemol/grammar-correction-t5-base",
                max_length=256,
                # device=0 if torch.cuda.is_available() else -1
            )
    
    def suggest(self, text: str) -> str:
        self._load()
        result = self.model(f"grammar: {text}")
        return result[0]["generated_text"]