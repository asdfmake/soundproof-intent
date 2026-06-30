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

    def get_intent(self, text: str, confidence_threshold: float = 0.75) -> tuple[CallCenterIntent, float]:
        embedding = self.embedding_model.encode([text])

        probabilities = self.classifier.predict_proba(embedding)[0]
        
        max_probability = probabilities.max()
        best_prediction_index = probabilities.argmax()

        predicted_intent_name = self.classifier.classes_[best_prediction_index]
        
        print(f"Top prediction: '{predicted_intent_name}' with confidence {max_probability:.2f}")

        if max_probability < confidence_threshold:
            print(f"Confidence is below threshold of {confidence_threshold}. Returning 'not_specified'.")
            return CallCenterIntent.NOT_SPECIFIED, float(max_probability)
        
        # Otherwise, return the predicted intent and its confidence
        return CallCenterIntent(str(predicted_intent_name)), float(max_probability)
