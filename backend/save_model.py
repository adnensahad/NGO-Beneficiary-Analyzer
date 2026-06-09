import pandas as pd
import joblib

from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier

df = pd.read_csv("data/beneficiaries.csv")

le1 = LabelEncoder()
le2 = LabelEncoder()
le3 = LabelEncoder()
le4 = LabelEncoder()

df["employment_status"] = le1.fit_transform(df["employment_status"])
df["education_level"] = le2.fit_transform(df["education_level"])
df["disability_status"] = le3.fit_transform(df["disability_status"])
df["eligibility_status"] = le4.fit_transform(df["eligibility_status"])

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

y = df["eligibility_status"]

model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

model.fit(X, y)

joblib.dump(model, "models/eligibility_model.pkl")

print("Model Saved Successfully!")