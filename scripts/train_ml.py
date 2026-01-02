import pandas as pd
import pickle
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# Load Data
data = pd.read_csv("../data/intrusion_data.csv")
X = data.drop("Label", axis=1)
y = data["Label"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

models = {
    "RandomForest": RandomForestClassifier(),
    "DecisionTree": DecisionTreeClassifier(),
    "SVM": SVC(probability=True),
    "LogisticRegression": LogisticRegression()
}

print("--- Training Machine Learning Models ---")
for name, model in models.items():
    model.fit(X_train, y_train)
    acc = accuracy_score(y_test, model.predict(X_test))
    print(f"{name} Accuracy: {acc*100:.2f}%")
    
    # Save the best one (usually Random Forest)
    if name == "RandomForest":
        with open("../models/rf_model.pkl", "wb") as f:
            pickle.dump(model, f)

print("\n✅ Best ML model saved to /models/rf_model.pkl")