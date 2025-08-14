import pandas as pd
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import OneHotEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
from xgboost import XGBClassifier
from scipy.sparse import hstack
from imblearn.over_sampling import SMOTE
import joblib
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
# In train_model.py, replace model.fit with:

# Step 1: Load dataset
print("📂 Loading dataset...")
df = pd.read_csv("ai_companion_dataset.csv")

# Step 2: Feature engineering
print("🧹 Preprocessing data...")
def extract_features(message, context=None):
    features = {}
    features["is_question"] = int("?" in message)  # Ensure numeric (0 or 1)
    return pd.Series(features)

# Apply custom features
extra_features = df.apply(lambda row: extract_features(row["message"], row["context"]), axis=1)
extra_features[["is_name_mentioned", "is_about_you", "is_addressing_you", "is_topic_known"]] = df[
    ["is_name_mentioned", "is_about_you", "is_addressing_you", "is_topic_known"]
].astype(int)

# One-hot encode personality
encoder = OneHotEncoder(sparse_output=True)
personality_encoded = encoder.fit_transform(df[["personality"]])

# TF-IDF for message and context
df["context"] = df["context"].fillna("")
df["combined_text"] = df["message"] + " " + df["context"]
tfidf = TfidfVectorizer(max_features=5000)
tfidf_features = tfidf.fit_transform(df["combined_text"])

# Combine features
X = hstack([tfidf_features, personality_encoded, extra_features])
y = df["should_reply"].astype(int)

# Step 3: Balance dataset
print("⚖️ Balancing dataset...")
smote = SMOTE(random_state=42)
X_resampled, y_resampled = smote.fit_resample(X, y)

# Step 4: Train-test split
X_train, X_test, y_train, y_test = train_test_split(X_resampled, y_resampled, test_size=0.2, random_state=42)

# Step 5: Train model
print("🏋️ Training model...")
model = XGBClassifier(n_estimators=100, max_depth=5, random_state=42, reg_lambda=2.0, reg_alpha=1.0)
model.fit(X_train, y_train)

# Step 6: Feature importance
print("📈 Feature importance...")
feature_names = tfidf.get_feature_names_out().tolist() + \
                encoder.get_feature_names_out(["personality"]).tolist() + \
                ["is_name_mentioned", "is_about_you", "is_addressing_you", "is_topic_known", "is_question"]
importances = model.feature_importances_
for name, importance in sorted(zip(feature_names, importances), key=lambda x: x[1], reverse=True)[:10]:
    print(f"{name}: {importance:.4f}")

# Step 7: Evaluate
print("📊 Evaluating model...")
y_pred = model.predict(X_test)
print(classification_report(y_test, y_pred))

# Step 8: Save model and preprocessors
print("💾 Saving model...")
joblib.dump(model, "ai_companion_model.pkl")
joblib.dump(tfidf, "tfidf.pkl")
joblib.dump(encoder, "encoder.pkl")
print("🎉 Done! Model and preprocessors saved.")