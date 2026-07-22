import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
import joblib

DATA_PATH = "data/shark_tank_us.csv"
MODEL_DIR = "models"
os.makedirs(MODEL_DIR, exist_ok=True)

print("⚡ Loading Shark Tank Dataset...")
if not os.path.exists(DATA_PATH):
    raise FileNotFoundError(f"Missing dataset! Place the Kaggle CSV at: {DATA_PATH}")

df = pd.read_csv(DATA_PATH)
df = df.dropna(subset=['Got Deal'])
df['Got Deal'] = df['Got Deal'].astype(int)

leakage_cols = ['Total Deal Amount', 'Total Deal Equity', 'Deal Valuation', 'Number of Sharks in Deal', 'Loan', 'Royalty Deal']
df = df.drop(columns=[col for col in leakage_cols if col in df.columns], errors='ignore')

feature_cols = ['Original Offered Equity', 'Valuation Requested', 'Original Ask Amount', 'Multiple Entrepreneurs', 'US Viewership', 'Pitch Number', 'Episode Number']
X = df[[col for col in feature_cols if col in df.columns]].copy()
y = df['Got Deal']
X = X.fillna(X.median(numeric_only=True))

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=42, stratify=y)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "Random Forest": RandomForestClassifier(random_state=42),
    "Gradient Boosting": GradientBoostingClassifier(random_state=42)
}

print("\n📊 Evaluating Models:")
for name, model in models.items():
    model.fit(X_train_scaled, y_train)
    preds = model.predict(X_test_scaled)
    print(f"{name}: Accuracy = {accuracy_score(y_test, preds):.3f}")

print("\n💾 Model script complete!")
