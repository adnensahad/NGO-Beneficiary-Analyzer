import joblib
import pandas as pd

model = joblib.load("models/eligibility_model.pkl")

print("Enter Applicant Details")

age = int(input("Age: "))
family_income = int(input("Family Income: "))
family_members = int(input("Family Members: "))
employment_status = int(input("Employment Status (0=Employed, 1=Unemployed): "))
education_level = int(input("Education Level (0=Diploma, 1=Graduate, 2=Postgraduate, 3=Undergraduate): "))
disability_status = int(input("Disability Status (0=No, 1=Yes): "))

new_data = pd.DataFrame(
    [[
        age,
        family_income,
        family_members,
        employment_status,
        education_level,
        disability_status
    ]],
    columns=[
        "age",
        "family_income",
        "family_members",
        "employment_status",
        "education_level",
        "disability_status"
    ]
)

prediction = model.predict(new_data)

if prediction[0] == 1:
    print("\nEligible")
else:
    print("\nNot Eligible")