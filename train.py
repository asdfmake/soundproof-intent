import json
import joblib
from sentence_transformers import SentenceTransformer
from sklearn.linear_model import LogisticRegression
from src.intents_enum import CallCenterIntent

# Load data
with open("data/intents.json", "r") as f:
    training_data = json.load(f)

# Verify keys match Enum
X_texts = []
y_labels = []
for intent_str, phrases in training_data.items():
    if intent_str in [e.value for e in CallCenterIntent]:
        for phrase in phrases:
            X_texts.append(phrase)
            y_labels.append(intent_str)

print("Training model locally...")
embedding_model = SentenceTransformer("all-MiniLM-L6-v2")
X_train = embedding_model.encode(X_texts)

classifier = LogisticRegression(class_weight="balanced")
classifier.fit(X_train, y_labels)

# Save to the models directory
joblib.dump(classifier, "models/intent_classifier.joblib")
print("Saved models/intent_classifier.joblib successfully!")
