import torch
from transformers import pipeline

class SentimentModel:
    def __init__(self):
        self.model = None
    
    def _load(self):
        if self.model is None:
            self.model = pipeline(
                "sentiment-analysis",
                model="cardiffnlp/twitter-xlm-roberta-base-sentiment",
                return_all_scores=True,
                truncation=True,
                max_length=512,
                #device=0 if torch.cuda.is_available() else -1
            )
    
    def predict(self, text: str):
        self._load()
        results = self.model(text)
        mapping = {"LABEL_0": "negative", "LABEL_1": "neutral", "LABEL_2": "positive"}
        return {mapping[r["label"]]: r["score"] for r in results}