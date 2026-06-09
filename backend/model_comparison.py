import pandas as pd

from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

df = pd.read_csv("data/beneficiaries.csv")

for col in [
    "employment_status",
    "education_level",
    "disability_status",
    "eligibility_status"
]:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])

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

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

dt = DecisionTreeClassifier()
rf = RandomForestClassifier()

dt.fit(X_train, y_train)
rf.fit(X_train, y_train)

dt_acc = accuracy_score(
    y_test,
    dt.predict(X_test)
)

rf_acc = accuracy_score(
    y_test,
    rf.predict(X_test)
)

from sklearn.metrics import accuracy_score, precision_score, recall_score

dt_pred = dt.predict(X_test)
rf_pred = rf.predict(X_test)

dt_acc = accuracy_score(y_test, dt_pred)
dt_prec = precision_score(y_test, dt_pred)
dt_rec = recall_score(y_test, dt_pred)

rf_acc = accuracy_score(y_test, rf_pred)
rf_prec = precision_score(y_test, rf_pred)
rf_rec = recall_score(y_test, rf_pred)

print("Decision Tree")
print("Accuracy:", dt_acc)
print("Precision:", dt_prec)
print("Recall:", dt_rec)

print("\nRandom Forest")
print("Accuracy:", rf_acc)
print("Precision:", rf_prec)
print("Recall:", rf_rec)

if rf_acc >= dt_acc:
    print("\nBest Model: Random Forest")
else:
    print("\nBest Model: Decision Tree")