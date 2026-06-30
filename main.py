from src.predictor import IntentPredictor
from src.intents_enum import CallCenterIntent
import os

# Ensure the model exists before starting the app loop
if not os.path.exists("models/intent_classifier.joblib"):
    print("Error: models/intent_classifier.joblib not found. Please run train.py first to generate your model.")
    exit(1)

# Initialize once when the server boots
predictor = IntentPredictor()

def handle_incoming_call_text(user_sentence: str):
    intent = predictor.get_intent(user_sentence)
    
    # Clean programmatic routing logic
    if intent == CallCenterIntent.ASKING_CREDIT:
        return f"Intent detected: {intent.value} -> Action: Routing to Line of Credit agents..."
    elif intent == CallCenterIntent.TECH_SUPPORT:
        return f"Intent detected: {intent.value} -> Action: Routing to Internet Diagnostics..."
    elif intent == CallCenterIntent.BILLING_DISPUTE:
        return f"Intent detected: {intent.value} -> Action: Routing to Billing and Accounts..."
    else:
        return f"Intent detected: {intent.value} -> Action: Routing to General Reception..."

if __name__ == "__main__":
    # Test runtime examples
    print(handle_incoming_call_text("Can I get a loan for my business?"))
    print(handle_incoming_call_text("My wi-fi router is flashing a solid amber light."))
