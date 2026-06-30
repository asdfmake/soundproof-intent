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
    confidence_threshold: float | None = None

@app.post("/predict_intent")
async def predict_intent(input_text: TextInput):
    # Prepare arguments for the get_intent function
    kwargs = {"text": input_text.text}
    if input_text.confidence_threshold is not None:
        kwargs["confidence_threshold"] = input_text.confidence_threshold

    # Get the predicted intent and the confidence score from the predictor
    intent, confidence = predictor.get_intent(**kwargs)
    
    # Return the intent and the confidence score in the response
    return {"intent": intent.value, "confidence": confidence}
    
@app.get("/train")
def train_model():
    # Run the training script to generate the model
    os.system("python train.py")
    return {"message": "Training completed. Model updated."}

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
