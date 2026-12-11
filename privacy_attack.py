import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# 1. Load a clinical dataset (Breast Cancer dataset)
print("Loading clinical dataset...")
data = load_breast_cancer()
X, y = data.data, data.target

# 2. Split the data into Training and Testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# 3. Train a Machine Learning Model (Random Forest)
print("Training the ML model...")
model = RandomForestClassifier(random_state=42)
model.fit(X_train, y_train)

# Check how accurate it is on the test set
y_pred = model.predict(X_test)
print(f"Model Accuracy: {accuracy_score(y_test, y_pred) * 100:.2f}%\n")

# ==========================================
# 🚨 THE PRIVACY ATTACK (Membership Inference)
# ==========================================
print("--- Executing Membership Inference Attack ---")

# ML models usually output a "probability" (confidence) score.
# They tend to be MUCH more confident on data they were trained on 
# compared to data they have never seen before.

# Get the confidence scores (probabilities) for the training data
train_probs = model.predict_proba(X_train)
# Get the confidence scores for the testing data (unseen)
test_probs = model.predict_proba(X_test)

# Let's extract the highest confidence score for each prediction
train_max_probs = np.max(train_probs, axis=1)
test_max_probs = np.max(test_probs, axis=1)

# Calculate the average confidence on training vs testing data
avg_train_conf = np.mean(train_max_probs)
avg_test_conf = np.mean(test_max_probs)

print(f"Average Confidence on Training Data (Patients used to train): {avg_train_conf * 100:.2f}%")
print(f"Average Confidence on Testing Data (Unseen patients): {avg_test_conf * 100:.2f}%")

# ==========================================
# 💡 THE ATTACK LOGIC
# ==========================================
# An attacker can set a threshold. If the model is highly confident (e.g., > 90%),
# the attacker guesses that this patient WAS in the training data.

threshold = 0.90
# Count how many training points exceed the threshold
train_leaks = np.sum(train_max_probs > threshold)
# Count how many test points exceed the threshold
test_leaks = np.sum(test_max_probs > threshold)

print(f"\nAttacker's Results (Threshold: {threshold * 100}% confidence):")
print(f"Potential training data leaks detected: {train_leaks} records")
print(f"Potential test data false alarms: {test_leaks} records")

if avg_train_conf > avg_test_conf:
    print("\n⚠️ VULNERABILITY DETECTED: The model is overly confident on its training data.")
    print("This means an attacker can successfully infer if a patient's data was used for training.")
    print("Mitigation: Train the model with Differential Privacy or limit the output probabilities.")