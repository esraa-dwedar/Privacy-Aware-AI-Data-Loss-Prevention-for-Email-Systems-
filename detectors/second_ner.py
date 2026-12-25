"""Second NER baseline, independent of spaCy/Presidio: GLiNER with PII labels.
Needs `pip install gliner`; the model is downloaded from Hugging Face on first use."""
from __future__ import annotations
from detectors import Detection

LABELS = {
    "password": "CREDENTIAL", "api key": "CREDENTIAL",
    "credit card number": "FINANCIAL", "bank account number": "FINANCIAL", "iban": "FINANCIAL",
    "social security number": "PERSONAL_ID", "national id number": "PERSONAL_ID",
    "passport number": "PERSONAL_ID", "phone number": "PERSONAL_ID", "email address": "PERSONAL_ID",
    "home address": "PERSONAL_ID", "date of birth": "PERSONAL_ID",
}


class GlinerDetector:
    name = "gliner_pii"

    def __init__(self, model="urchade/gliner_multi_pii-v1", threshold=0.5, loader=None):
        if loader is None:
            from gliner import GLiNER
            loader = GLiNER.from_pretrained
        self.model, self.threshold = loader(model), threshold

    def detect(self, text):
        ents = self.model.predict_entities(text, list(LABELS), threshold=self.threshold)
        return [Detection(e["start"], e["end"], LABELS[e["label"]], float(e["score"]), self.name, e["label"])
                for e in ents]
