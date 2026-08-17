import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import joblib
import os
import matplotlib.pyplot as plt
import seaborn as sns

# ====================== LOAD DATA ======================
print("Loading dataset...")
df = pd.read_csv("../data/electrical_data.csv")

print(f"Dataset shape: {df.shape}")
print("\nFault Type Distribution:")
print(df["Fault_Type"].value_counts().sort_index())

# ====================== PREPARE DATA ======================
X = df.drop("Fault_Type", axis=1)
y = df["Fault_Type"]

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Scale features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ====================== TRAIN MODELS ======================
models = {
    "Decision Tree": DecisionTreeClassifier(random_state=42, max_depth=10),
    "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1),
    "XGBoost": XGBClassifier(random_state=42, eval_metric='mlogloss', use_label_encoder=False)
}

results = {}

print("\n" + "="*50)
print("TRAINING MODELS...")
print("="*50)

for name, model in models.items():
    print(f"\nTraining {name}...")
    
    model.fit(X_train_scaled, y_train)
    y_pred = model.predict(X_test_scaled)
    
    acc = accuracy_score(y_test, y_pred)
    results[name] = {
        "model": model,
        "accuracy": acc,
        "predictions": y_pred
    }
    
    print(f"{name} Accuracy: {acc:.4f}")
    print(classification_report(y_test, y_pred, 
          target_names=["Normal", "Overload", "Overheating", "Voltage Instability", "Short Circuit Risk"]))

# ====================== SELECT BEST MODEL ======================
best_model_name = max(results, key=lambda x: results[x]["accuracy"])
best_model = results[best_model_name]["model"]
best_accuracy = results[best_model_name]["accuracy"]

print("\n" + "="*50)
print(f"BEST MODEL: {best_model_name} with Accuracy: {best_accuracy:.4f}")
print("="*50)

# ====================== SAVE MODEL & SCALER ======================
os.makedirs("../models", exist_ok=True)

joblib.dump(best_model, "../models/fault_model.joblib")
joblib.dump(scaler, "../models/scaler.joblib")

print("\n✅ Best model and scaler saved successfully!")
print("📁 Model saved at: ../models/fault_model.joblib")
print("📁 Scaler saved at: ../models/scaler.joblib")

# ====================== CONFUSION MATRIX ======================
y_pred_best = results[best_model_name]["predictions"]
cm = confusion_matrix(y_test, y_pred_best)

plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=["Normal", "Overload", "Overheating", "Voltage Inst.", "Short Circuit"],
            yticklabels=["Normal", "Overload", "Overheating", "Voltage Inst.", "Short Circuit"])
plt.title(f"Confusion Matrix - {best_model_name}")
plt.ylabel("Actual")
plt.xlabel("Predicted")
plt.tight_layout()
plt.savefig("../models/confusion_matrix.png")
print("📊 Confusion matrix saved at: ../models/confusion_matrix.png")

print("\n🎉 Model training completed successfully!")