import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# Load dataset
df = pd.read_csv("data/beneficiaries.csv")

print("Dataset Loaded Successfully\n")

# Encode categorical columns
le1 = LabelEncoder()
le2 = LabelEncoder()
le3 = LabelEncoder()
le4 = LabelEncoder()

df["employment_status"] = le1.fit_transform(df["employment_status"])
df["education_level"] = le2.fit_transform(df["education_level"])
df["disability_status"] = le3.fit_transform(df["disability_status"])
df["eligibility_status"] = le4.fit_transform(df["eligibility_status"])

# Features (remove text columns)
X = df[
    [
        "age",
        "family_income",
        "family_members",
        "employment_status",
        "education_level",
        "disability_status"
    ]
]

# Target column
y = df["eligibility_status"]

print("Features:\n")
print(X.head())

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Train model
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    confusion_matrix,
    classification_report
)

accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)

print("Model Accuracy:", accuracy)
print("Precision:", precision)
print("Recall:", recall)

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(y_test, y_pred))