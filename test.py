import pandas as pd
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import OneHotEncoder
from scipy.sparse import hstack
import joblib

# Load model and preprocessors
print("📂 Loading model and preprocessors...")
model = joblib.load("ai_companion_model.pkl")
tfidf = joblib.load("tfidf.pkl")
encoder = joblib.load("encoder.pkl")

def extract_features(message, context=None):
    features = {}
    features["is_question"] = int("?" in message)  # Ensure numeric (0 or 1)
    return pd.Series(features)

def should_ai_respond(message, ai_name, personality, is_topic_known, context=None):
    # Normalize message to use @AI_NAME for consistency with training
    message_normalized = message.replace(f"@{ai_name}", "@AI_NAME").replace(f"{ai_name}", "@AI_NAME")
    
    # Create feature DataFrame
    features = pd.DataFrame({
        "message": [message_normalized],
        "is_name_mentioned": [int(f"@{ai_name.lower()}" in message.lower() or ai_name.lower() in message.lower())],
        "is_about_you": [int(ai_name.lower() in message.lower())],
        "is_addressing_you": [int(f"@{ai_name.lower()}" in message.lower() or ai_name.lower() in message.lower())],
        "is_topic_known": [int(is_topic_known)],
        "personality": [personality],
        "context": [context if context else ""]
    })
    
    # Extract custom features
    extra_features = features.apply(lambda row: extract_features(row["message"], row["context"]), axis=1)
    extra_features[["is_name_mentioned", "is_about_you", "is_addressing_you", "is_topic_known"]] = features[
        ["is_name_mentioned", "is_about_you", "is_addressing_you", "is_topic_known"]
    ].astype(int)
    
    # One-hot encode personality
    personality_encoded = encoder.transform(features[["personality"]])
    
    # TF-IDF for combined message and context
    combined_text = features["message"] + " " + features["context"]
    tfidf_features = tfidf.transform(combined_text)
    
    # Combine features
    X = hstack([tfidf_features, personality_encoded, extra_features])
    
    # Predict
    should_respond = model.predict(X)[0]
    confidence = model.predict_proba(X)[0][1 if should_respond else 0]
    
    # Debug output
    print("\nDebug Features:")
    print(f"Message (normalized): {message_normalized}")
    print(f"is_name_mentioned: {extra_features['is_name_mentioned'].iloc[0]}")
    print(f"is_about_you: {extra_features['is_about_you'].iloc[0]}")
    print(f"is_addressing_you: {extra_features['is_addressing_you'].iloc[0]}")
    print(f"is_topic_known: {extra_features['is_topic_known'].iloc[0]}")
    print(f"is_question: {extra_features['is_question'].iloc[0]}")
    print(f"Personality: {personality}")
    print(f"Context: {context}")
    
    return should_respond, confidence

# Example usage
if __name__ == "__main__":
    test_cases = [
        {
            "message": "Hey @Luna, what’s your take on sci-fi movies?",
            "ai_name": "Luna",
            "personality": "outgoing",
            "is_topic_known": True,
            "context": None
        },
        {
            "message": "I loved that movie!",
            "ai_name": "Max",
            "personality": "neutral",
            "is_topic_known": True,
            "context": None
        },
        {
            "message": "Luna, you were right about AI ethics!",
            "ai_name": "Luna",
            "personality": "shy",
            "is_topic_known": True,
            "context": "@Luna said AI ethics are complex."
        },
        {
            "message": "Anyone into sports?",
            "ai_name": "Alex",
            "personality": "neutral",
            "is_topic_known": False,
            "context": None
        },
        {
            "message": "I miss @Max’s insights.",
            "ai_name": "Max",
            "personality": "outgoing",
            "is_topic_known": True,
            "context": None
        }
    ]
    
    print("🧪 Testing model...")
    for i, test in enumerate(test_cases, 1):
        should_respond, confidence = should_ai_respond(
            test["message"], test["ai_name"], test["personality"], test["is_topic_known"], test["context"]
        )
        print(f"\nTest {i}:")
        print(f"Message: {test['message']}")
        print(f"AI Name: {test['ai_name']}")
        print(f"Personality: {test['personality']}")
        print(f"Topic Known: {test['is_topic_known']}")
        print(f"Context: {test['context']}")
        print(f"Should Respond: {bool(should_respond)} (Confidence: {confidence:.2f})")