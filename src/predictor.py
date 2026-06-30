import joblib
import os
from sentence_transformers import SentenceTransformer
from src.intents_enum import CallCenterIntent

class IntentPredictor:
    def __init__(self, model_path="models/intent_classifier.joblib"):
        # Load embedding model (downloads to cache on first run, then stays local)
        self.embedding_model = SentenceTransformer("all-MiniLM-L6-v2")
        # Load the custom trained logic
        self.classifier = joblib.load(model_path)

    def get_intent(self, text: str) -> CallCenterIntent:
        embedding = self.embedding_model.encode([text])
        predicted_string = self.classifier.predict(embedding)[0]
        return CallCenterIntent(str(predicted_string))
