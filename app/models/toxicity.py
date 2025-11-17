import torch
from transformers import pipeline

class ToxicityModel:
    def __init__(self):
        self.model = None
    
    def _load(self):
        if self.model is None:
            self.model = pipeline(
                "text-classification",
                model="unitary/toxic-bert",
                return_all_scores=True,
                truncation=True,
                max_length=512,
                #device=0 if torch.cuda.is_available() else -1
            )
    
    def predict(self, text: str):
        self._load()
        results = self.model(text)
        return {r["label"]: r["score"] for r in results}