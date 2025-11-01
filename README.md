# Titanic Survival Prediction Project

This project predicts passenger survival on the Titanic using supervised machine learning techniques.  
It applies a complete workflow — from data preprocessing and feature engineering to model tuning, evaluation, and final prediction generation.  

---

## Dataset Overview

The Titanic dataset presents a binary classification problem where the target variable is **Survived** (1 = survived, 0 = did not survive). 
It contains demographic and travel information for passengers aboard the Titanic, along with their survival status.

Each passenger is described by features such as:
- **Name** - Passenger's name with title
- **Pclass** - Passenger class (1st, 2nd, 3rd)
- **Sex** - Gender of the passenger
- **Age** - Age in years
- **SibSp** - Number of siblings/spouses aboard
- **Parch** - Number of parents/children aboard
- **Fare** - Ticket fare paid
- **Embarked** - Port of embarkation (C = Cherbourg, Q = Queenstown, S = Southampton)

---

## Project Key Steps

### 1. Data Preparation
- Missing values are handled for both numerical and categorical features.
- Feature transformations and encodings are applied through a **Scikit-learn Pipeline** and **ColumnTransformer**.
- New features such as **FamilySize**, **AgeGroup**, and **Title** are engineered to enrich the dataset.

### 2. Model Building
Two main models are developed and tuned:
- **Logistic Regression**
- **Support Vector Classifier (SVC)**

Each model is wrapped in a preprocessing pipeline and tuned using **GridSearchCV** with 5-fold cross-validation.

### 3. Model Evaluation
Performance is measured using:
- Accuracy  
- Precision  
- Recall  
- F1 Score  
- ROC-AUC  

Both models perform competitively, with Logistic Regression achieving slightly higher accuracy and AUC, while SVC offers stronger recall.

### 4. Final Model Selection
- **Logistic Regression** is selected as the final model due to its:
  - Higher AUC (0.868)
  - Balanced performance across metrics
  - Simplicity and interpretability

### 5. Test Set Prediction
The final model is used to predict survival outcomes for the test dataset, producing the final submission predictions.

---

## Results Summary

| Model               | Accuracy  | Precision  | Recall   | F1 Score  | ROC-AUC  |
|---------------------|-----------|------------|----------|-----------|----------|
| Logistic Regression | 0.832     | 0.810      | 0.739    | 0.773     | 0.868    |
| SVC                 | 0.821     | 0.747      | 0.812    | 0.778     | 0.853    |

**Final Model:** Logistic Regression   

---

## How to Run the Project

### 1. Clone the Repository
```bash
git clone https://github.com/Batouls1/Titanic_Survivors_Prediction.git
cd Titanic_Survivors_Prediction
```
### 2. Create a Virtual Environment
```bash
python -m venv venv
source venv/bin/activate     # For macOS/Linux
venv\Scripts\activate.bat    # For Windows 
```
### 3. Install Dependencies
```bash
pip install -r requirements.txt
```
### 4. Run the Jupyter Notebook
```bash
jupyter notebook titanic_survivors_prediction.ipynb
```
