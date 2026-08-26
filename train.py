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

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "data", "shark_tank_us.csv")
MODEL_DIR = os.path.join(BASE_DIR, "models")
os.makedirs(MODEL_DIR, exist_ok=True)

print("⚡ Loading Shark Tank Dataset...")
if not os.path.exists(DATA_PATH):
    raise FileNotFoundError(
        "Missing dataset! Download the Kaggle Shark Tank US CSV and place it at:\n"
        f"  {DATA_PATH}"
    )

df = pd.read_csv(DATA_PATH)

required_columns = [
    "Got Deal",
    "Original Offered Equity",
    "Valuation Requested",
    "Original Ask Amount",
    "Multiple Entrepreneurs",
    "US Viewership",
    "Pitch Number",
    "Episode Number",
]
missing_columns = [col for col in required_columns if col not in df.columns]
if missing_columns:
    raise ValueError(
        "Dataset is missing required columns: " + ", ".join(missing_columns)
    )

df = df.dropna(subset=["Got Deal"]).copy()
df["Got Deal"] = pd.to_numeric(df["Got Deal"], errors="coerce")
df = df.dropna(subset=["Got Deal"])
df["Got Deal"] = df["Got Deal"].astype(int)

leakage_cols = [
    "Total Deal Amount",
    "Total Deal Equity",
    "Deal Valuation",
    "Number of Sharks in Deal",
    "Loan",
    "Royalty Deal",
]
df = df.drop(columns=[col for col in leakage_cols if col in df.columns], errors="ignore")

feature_cols = [
    "Original Offered Equity",
    "Valuation Requested",
    "Original Ask Amount",
    "Multiple Entrepreneurs",
    "US Viewership",
    "Pitch Number",
    "Episode Number",
]
X = df[feature_cols].copy()
y = df["Got Deal"]

# Convert all model inputs to numeric. Invalid cells become NaN and are imputed below.
for col in feature_cols:
    X[col] = pd.to_numeric(X[col], errors="coerce")

X = X.fillna(X.median())

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "Random Forest": RandomForestClassifier(random_state=42),
    "Gradient Boosting": GradientBoostingClassifier(random_state=42),
}

results = []
trained_models = {}

print("\n📊 Evaluating Models:")
for name, model in models.items():
    model.fit(X_train_scaled, y_train)
    preds = model.predict(X_test_scaled)
    probs = model.predict_proba(X_test_scaled)[:, 1]

    metrics = {
        "Model": name,
        "Accuracy": accuracy_score(y_test, preds),
        "Precision": precision_score(y_test, preds, zero_division=0),
        "Recall": recall_score(y_test, preds, zero_division=0),
        "F1": f1_score(y_test, preds, zero_division=0),
        "ROC-AUC": roc_auc_score(y_test, probs),
    }
    results.append(metrics)
    trained_models[name] = model

    print(
        f"{name}: Accuracy={metrics['Accuracy']:.3f}, "
        f"Precision={metrics['Precision']:.3f}, "
        f"Recall={metrics['Recall']:.3f}, "
        f"F1={metrics['F1']:.3f}, "
        f"ROC-AUC={metrics['ROC-AUC']:.3f}"
    )

results_df = pd.DataFrame(results).sort_values("F1", ascending=False)
best_name = results_df.iloc[0]["Model"]
best_model = trained_models[best_name]

artifact = {
    "model": best_model,
    "scaler": scaler,
    "feature_cols": feature_cols,
    "model_name": best_name,
    "results": results_df.to_dict(orient="records"),
}

model_path = os.path.join(MODEL_DIR, "best_model.pkl")
joblib.dump(artifact, model_path)
results_df.to_csv(os.path.join(MODEL_DIR, "model_results.csv"), index=False)

print(f"\n🏆 Best model: {best_name}")
print(f"💾 Saved model artifact to: {model_path}")
print("✅ Training complete!")
