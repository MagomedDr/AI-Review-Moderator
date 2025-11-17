import torch
import numpy as np
from transformers import AutoTokenizer, AutoModelForSequenceClassification

class Explain:
    def __init__(self):
        self.tokenizer = None
        self.model = None
    
    def _load(self):
        if self.model is None:
            model_name = "unitary/toxic-bert"
            self.tokenizer = AutoTokenizer.from_pretrained(model_name)
            self.model = AutoModelForSequenceClassification.from_pretrained(
                model_name,
                problem_type="multi_label_classification",
                output_attentions=True
            )
            self.model.eval()
    
    def predict_and_explain(self, text: str):
        self._load()
        inputs = self.tokenizer(text, return_tensors="pt", truncation=True, max_length=512)

        with torch.no_grad():
            outputs = self.model(**inputs)

        # Получаем attention из последнего слоя
        attentions = outputs.attentions[-1]  # [1, num_heads, seq_len, seq_len]
        avg_att = attentions.mean(dim=1).squeeze()  # [seq_len, seq_len]
        importance = avg_att.sum(dim=-1)  # [seq_len]

        tokens = self.tokenizer.convert_ids_to_tokens(inputs["input_ids"][0])
        scores = importance.cpu().numpy().tolist()
        return list(zip(tokens, scores))