from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import OneHotEncoder
from scipy.sparse import hstack
import joblib

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], 
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load model and preprocessors
print("📂 Loading model and preprocessors...")
model = joblib.load("app/model/ai_companion_model.pkl")
tfidf = joblib.load("app/model/tfidf.pkl")
encoder = joblib.load("app/model/encoder.pkl")

# Define input schema
class MessageInput(BaseModel):
    message: str
    ai_name: str
    personality: str
    is_topic_known: bool
    context: str | None = None

def extract_features(message, context=None):
    features = {}
    features["is_question"] = int("?" in message)
    return pd.Series(features)

@app.post("/predict_response")
async def predict_response(input: MessageInput):
    # Normalize message
    message_normalized = input.message.replace(f"@{input.ai_name}", "@AI_NAME").replace(f"{input.ai_name}", "@AI_NAME")
    
    # Create feature DataFrame
    features = pd.DataFrame({
        "message": [message_normalized],
        "is_name_mentioned": [int(f"@{input.ai_name.lower()}" in input.message.lower() or input.ai_name.lower() in input.message.lower())],
        "is_about_you": [int(input.ai_name.lower() in input.message.lower())],
        "is_addressing_you": [int(f"@{input.ai_name.lower()}" in input.message.lower() or input.ai_name.lower() in input.message.lower())],
        "is_topic_known": [int(input.is_topic_known)],
        "personality": [input.personality],
        "context": [input.context if input.context else ""]
    })
    
    # Extract custom features
    extra_features = features.apply(lambda row: extract_features(row["message"], row["context"]), axis=1)
    extra_features[["is_name_mentioned", "is_about_you", "is_addressing_you", "is_topic_known"]] = features[
        ["is_name_mentioned", "is_about_you", "is_addressing_you", "is_topic_known"]
    ].astype(int)
    
    # One-hot encode personality
    try:
        personality_encoded = encoder.transform(features[["personality"]])
    except ValueError:
        return {"error": f"Invalid personality: {input.personality}. Must be one of {encoder.categories_[0].tolist()}"}
    
    # TF-IDF for combined message and context
    combined_text = features["message"] + " " + features["context"]
    tfidf_features = tfidf.transform(combined_text)
    
    # Combine features
    X = hstack([tfidf_features, personality_encoded, extra_features])
    
    # Predict
    should_respond = model.predict(X)[0]
    confidence = model.predict_proba(X)[0][1 if should_respond else 0]
    
    return {
        "should_respond": bool(should_respond),
        "confidence": float(confidence),
        "ai_name": input.ai_name
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)