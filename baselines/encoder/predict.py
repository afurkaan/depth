"""DeBERTa-v3-base fine-tuned to tell human from AI text. Score: logit(AI) - logit(human) of the first 512 tokens."""
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer


class Encoder:
    def __init__(self, folder, device="cpu"):
        self.tokenizer = AutoTokenizer.from_pretrained(folder)
        self.model = AutoModelForSequenceClassification.from_pretrained(folder, dtype=torch.float32).to(device).eval()

    @torch.inference_mode()
    def score(self, text):
        inputs = self.tokenizer([text], truncation=True, max_length=512, return_tensors="pt").to(self.model.device)
        human, machine = self.model(**inputs).logits[0].tolist()
        return machine - human
