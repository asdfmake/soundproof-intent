from src.predictor import IntentPredictor
from src.intents_enum import CallCenterIntent
import os
from fastapi import FastAPI
from pydantic import BaseModel
import uvicorn

# Initialize FastAPI app
app = FastAPI()

# Ensure the model exists before starting the app loop
if not os.path.exists("models/intent_classifier.joblib"):
    print("Error: models/intent_classifier.joblib not found. Please run train.py first to generate your model.")
    exit(1)

# Initialize once when the server boots
predictor = IntentPredictor()

class TextInput(BaseModel):
    text: str

@app.post("/predict_intent")
async def predict_intent(input_text: TextInput):
    intent = predictor.get_intent(input_text.text)
    
    # Clean programmatic routing logic
    if intent == CallCenterIntent.ASKING_CREDIT:
        return {"intent": intent.value, "action": "Routing to Line of Credit agents..."}
    elif intent == CallCenterIntent.TECH_SUPPORT:
        return {"intent": intent.value, "action": "Routing to Internet Diagnostics..."}
    elif intent == CallCenterIntent.BILLING_DISPUTE:
        return {"intent": intent.value, "action": "Routing to Billing and Accounts..."}
    else:
        return {"intent": intent.value, "action": "Routing to General Reception..."}
    
@app.get("/train")
def train_model():
    # Run the training script to generate the model
    os.system("python train.py")
    return {"message": "Training completed. Model updated."}

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
