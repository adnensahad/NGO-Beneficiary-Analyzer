from fastapi import FastAPI, UploadFile, File
from pydantic import BaseModel
import pandas as pd
import joblib
import numpy as np

from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

app = FastAPI()

FILE_PATH = "data/beneficiaries.csv"
MODEL_PATH = "models/eligibility_model.pkl"


# ----------------------------
# Pydantic Models
# ----------------------------

class Beneficiary(BaseModel):
    name: str
    age: int
    family_income: int
    family_members: int
    employment_status: str
    education_level: str
    disability_status: str
    eligibility_status: str


class PredictionRequest(BaseModel):
    age: int
    family_income: int
    family_members: int
    employment_status: int
    education_level: int
    disability_status: int


# ----------------------------
# Home
# ----------------------------

@app.get("/")
def home():
    return {"message": "NGO Beneficiary Analyzer API"}


# ----------------------------
# GET ALL BENEFICIARIES
# ----------------------------

@app.get("/beneficiaries")
def get_all_beneficiaries():
    df = pd.read_csv(FILE_PATH)
    return df.to_dict(orient="records")


# ----------------------------
# ADD BENEFICIARY
# ----------------------------

@app.post("/beneficiaries")
def add_beneficiary(data: Beneficiary):

    df = pd.read_csv(FILE_PATH)

    new_record = pd.DataFrame([data.model_dump()])

    df = pd.concat([df, new_record], ignore_index=True)

    df.to_csv(FILE_PATH, index=False)

    return {"message": "Beneficiary added successfully"}


# ----------------------------
# UPDATE BENEFICIARY
# ----------------------------

@app.put("/beneficiaries/{id}")
def update_beneficiary(id: int, data: Beneficiary):

    df = pd.read_csv(FILE_PATH)

    if id >= len(df):
        return {"error": "Beneficiary not found"}

    df.loc[id] = data.model_dump()

    df.to_csv(FILE_PATH, index=False)

    return {"message": "Beneficiary updated successfully"}


# ----------------------------
# DELETE BENEFICIARY
# ----------------------------

@app.delete("/beneficiaries/{id}")
def delete_beneficiary(id: int):

    df = pd.read_csv(FILE_PATH)

    if id >= len(df):
        return {"error": "Beneficiary not found"}

    df = df.drop(id)

    df.to_csv(FILE_PATH, index=False)

    return {"message": "Beneficiary deleted successfully"}


# ----------------------------
# TRAIN MODEL
# ----------------------------

@app.post("/train")
def train_model():

    df = pd.read_csv(FILE_PATH)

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

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42
    )

    model = RandomForestClassifier(
        n_estimators=100,
        random_state=42
    )

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)

    joblib.dump(model, MODEL_PATH)

    return {
        "message": "Model trained successfully",
        "accuracy": accuracy,
        "training_samples": len(X_train),
        "test_samples": len(X_test)
    }


# ----------------------------
# PREDICT ELIGIBILITY
# ----------------------------

@app.post("/predict")
def predict(data: PredictionRequest):

    model = joblib.load(MODEL_PATH)

    input_data = np.array([
        [
            data.age,
            data.family_income,
            data.family_members,
            data.employment_status,
            data.education_level,
            data.disability_status
        ]
    ])

    prediction = model.predict(input_data)[0]

    confidence = max(model.predict_proba(input_data)[0])

    return {
        "prediction": "Eligible" if prediction == 1 else "Not Eligible",
        "confidence": float(confidence)
    }


# ----------------------------
# DASHBOARD
# ----------------------------

@app.get("/dashboard")
def dashboard():

    df = pd.read_csv(FILE_PATH)

    return {
        "total_applicants": len(df),
        "eligible_applicants": len(
            df[df["eligibility_status"] == "Eligible"]
        ),
        "non_eligible_applicants": len(
            df[df["eligibility_status"] == "Not Eligible"]
        ),
        "average_income": float(
            df["family_income"].mean()
        )
    }


# ----------------------------
# CSV UPLOAD
# ----------------------------

@app.post("/upload-csv")
async def upload_csv(file: UploadFile = File(...)):

    contents = await file.read()

    with open(FILE_PATH, "wb") as f:
        f.write(contents)

    return {
        "message": "CSV uploaded successfully"
    }