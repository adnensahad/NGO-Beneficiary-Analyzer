# NGO Beneficiary Analyzer

## Project Overview

The NGO Beneficiary Analyzer is a Machine Learning-based project that analyzes beneficiary data and predicts whether an applicant is eligible for NGO support. The project includes data exploration, visualization, preprocessing, model training, model saving, and eligibility prediction.

---

## Features

- Dataset Exploration
- Data Visualization
- Data Preprocessing
- Label Encoding
- Machine Learning Model Training
- Model Evaluation
- Eligibility Prediction
- Model Saving and Loading

---

## Technologies Used

- Python
- Pandas
- Matplotlib
- Seaborn
- Scikit-Learn
- Joblib

---

## Project Structure

NGO-Beneficiary-Analyzer

├── backend  
│   ├── dataset_exploration.py  
│   ├── preprocessing.py  
│   ├── model_training.py  
│   ├── save_model.py  
│   └── predict.py  

├── data  
│   └── beneficiaries.csv  

├── models  
│   └── eligibility_model.pkl  

├── screenshots  

└── README.md  

---

## How to Run the Project

### 1. Install Required Libraries

```bash
pip install pandas matplotlib seaborn scikit-learn joblib
```

### 2. Dataset Exploration

```bash
python backend/dataset_exploration.py
```

### 3. Data Preprocessing

```bash
python backend/preprocessing.py
```

### 4. Train the Machine Learning Model

```bash
python backend/model_training.py
```

### 5. Save the Trained Model

```bash
python backend/save_model.py
```

### 6. Predict Beneficiary Eligibility

```bash
python backend/predict.py
```

---

## Machine Learning Model

- Algorithm: Random Forest Classifier
- Number of Estimators: 100
- Random State: 42

---

## Sample Prediction Input

```text
Age: 25
Family Income: 100000
Family Members: 5
Employment Status: 1
Education Level: 3
Disability Status: 0
```

### Sample Output

```text
Not Eligible
```

---

## Learning Outcomes

- Data Analysis using Pandas
- Data Visualization using Matplotlib and Seaborn
- Data Preprocessing and Feature Engineering
- Machine Learning Model Development
- Model Evaluation and Prediction
- File Handling in Python
- Real-world NGO Data Analysis

---

## Author

Adnen Sahad