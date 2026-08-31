import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

class ClauseClassifier:
    def __init__(self, model_name='nlpaueb/legal-bert-base-uncased', device='cuda' if torch.cuda.is_available() else 'cpu'):
        self.device = device
        self.label_map = {
            0: "Termination",
            1: "Liability",
            2: "Governing Law",
            3: "Confidentiality",
            4: "Dispute Resolution"
        }
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        try:
            self.model = AutoModelForSequenceClassification.from_pretrained(
                model_name,
                num_labels=len(self.label_map),
                ignore_mismatched_sizes=True
            ).to(self.device)
            self.model.eval()
        except Exception as e:
            print(f"Warning: Failed to load sequence classification model: {e}")
            self.model = None

    def classify(self, clauses):
        if not clauses:
            return []
        if self.model is None:
            return ["Unknown" for _ in clauses]

        inputs = self.tokenizer(
            clauses,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=512
        ).to(self.device)

        with torch.no_grad():
            logits = self.model(**inputs).logits
        label_indices = torch.argmax(logits, dim=1).cpu().tolist()
        labels = [self.label_map.get(idx, f"Category {idx}") for idx in label_indices]
        return labels

