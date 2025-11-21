# train_rf.py
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import joblib
import os

# -------------------------
# Load SAME features as DNN/SVM
# -------------------------

DATA_DIR = os.path.join("..", "data")
MODEL_DIR = os.path.join("..", "models")
os.makedirs(MODEL_DIR, exist_ok=True)

X = np.load(os.path.join(DATA_DIR, "features.npy"))   # shape (N_windows, 42)
y = np.load(os.path.join(DATA_DIR, "labels.npy"))

print("Loaded X:", X.shape)
print("Loaded y:", y.shape)

# -------------------------
# Load SAME SCALER (important!)
# -------------------------

scaler_path = os.path.join(MODEL_DIR, "scaler.save")
scaler = joblib.load(scaler_path)

X_scaled = scaler.transform(X)

# -------------------------
# Train/Test Split
# -------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, stratify=y, random_state=42
)

# -------------------------
# Random Forest Model
# -------------------------

rf = RandomForestClassifier(
    n_estimators=300,
    max_depth=None,
    random_state=42,
    class_weight="balanced_subsample",
    n_jobs=-1
)

print("\nTraining Random Forest...")
rf.fit(X_train, y_train)

# -------------------------
# Evaluation
# -------------------------

y_pred = rf.predict(X_test)

acc = accuracy_score(y_test, y_pred)
print("\n🎯 Test Accuracy:", acc)

print("\n📌 Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("\n📌 Classification Report:")
print(classification_report(y_test, y_pred))

# -------------------------
# Save Model
# -------------------------

rf_path = os.path.join(MODEL_DIR, "rf_model.pkl")
joblib.dump(rf, rf_path)
print("\nSaved RF model to:", rf_path)
