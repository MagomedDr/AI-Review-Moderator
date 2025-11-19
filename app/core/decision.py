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
            toxicity_scores.get('severe_toxic', 0) > 0.5 or 
            toxicity_scores.get('threat', 0) > 0.3 or 
            toxicity_scores.get('identity_hate', 0) > 0.4
        )
        general_toxic = toxicity_scores.get("toxic", 0) > 0.8

        should_block = severe_toxic or general_toxic

        explanation = None
        rewrite_suggestion = None

        if should_block:
            try:
                explanation = self.explainer.explain(text)
            except Exception:
                explanation = None
        else:
            negative_score = sentiment_scores.get("negative", 0)
            toxic_score = toxicity_scores.get("toxic", 0)
            
            if negative_score > 0.7 and toxic_score > 0.4:
                try:
                    rewrite_suggestion = self.rewriter.suggest(text)
                except Exception:
                    rewrite_suggestion = None
        
        verdict = {
            "text": text,
            "timestamp": datetime.utcnow().isoformat(),
            "blocked": should_block,
            "reasons": {
                "toxicity": toxicity_scores,
                "sentiment": sentiment_scores
            },
            "rewrite_suggestion": rewrite_suggestion,
            "explanation": explanation
        }

        # with open(self.log_file, "a", encoding="utf-8") as f:
        #     f.write(json.dumps(verdict, ensure_ascii=False) + "\n")

        return verdict