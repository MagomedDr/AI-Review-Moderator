import json
from datetime import datetime
from pathlib import Path

class DecisionEngine:
    def __init__(self, toxicity_model, sentiment_model, rewrite_model, explainer):
        self.toxicity = toxicity_model
        self.sentiment = sentiment_model
        self.rewriter = rewrite_model
        self.explainer = explainer
        # self.log_file = Path("moderation_logs.jsonl")
        # self.log_file.parent.mkdir(exist_ok=True)
    
    def moderate(self, text: str):
        toxicity_scores = self.toxicity.predict(text)
        sentiment_scores = self.sentiment.predict(text)

        severe_toxic = (
            toxicity_scores.get('severe_toxic', 0) > 0.5
        )