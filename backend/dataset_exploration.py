import pandas as pd
from sklearn.preprocessing import LabelEncoder

df = pd.read_csv("data/beneficiaries.csv")

print("Original Dataset:\n")
print(df)

le1 = LabelEncoder()
le2 = LabelEncoder()
le3 = LabelEncoder()
le4 = LabelEncoder()

df["employment_status"] = le1.fit_transform(df["employment_status"])
df["education_level"] = le2.fit_transform(df["education_level"])
df["disability_status"] = le3.fit_transform(df["disability_status"])
df["eligibility_status"] = le4.fit_transform(df["eligibility_status"])

print("\nEncoded Dataset:\n")
print(df)