import sqlite3

conn = sqlite3.connect("ngo.db")
cursor = conn.cursor()

cursor.execute("""
CREATE TABLE IF NOT EXISTS beneficiaries (
    id INTEGER PRIMARY KEY,
    name TEXT,
    age INTEGER,
    family_income INTEGER,
    eligibility TEXT
)
""")

conn.commit()
conn.close()

print("Database and table created successfully!")