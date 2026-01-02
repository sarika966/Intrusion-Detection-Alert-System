import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import pickle
import os

# Load dataset
data = pd.read_csv("../dataset/intrusion_data.csv")

# Ensure column names are exactly what the script expects
# This prevents the KeyError "label" vs "Label"
X = data.drop("Label", axis=1)
y = data["Label"]

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train model
model = RandomForestClassifier(n_estimators=100)
model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)

# Evaluation
accuracy = accuracy_score(y_test, y_pred)
print("✅ Model Evaluation Results")
print(f"Accuracy: {accuracy * 100:.2f}%")

# --- UPDATED SAVE SECTION ---
# Since you are already in the 'model' folder, just save it directly
with open("ids_model.pkl", "wb") as f:
    pickle.dump(model, f)

print("\n✅ Model saved successfully as ids_model.pkl in the current directory")