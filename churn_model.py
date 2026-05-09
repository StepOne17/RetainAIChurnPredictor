import os
from dotenv import load_dotenv
import pandas as pd
import numpy as np

load_dotenv()
import matplotlib.pyplot as plt
import seaborn as sns
from sqlalchemy import create_engine
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from xgboost import XGBClassifier
from sklearn.metrics import classification_report

db_url = os.getenv('DB_CONNECTION_STRING')
engine = create_engine(db_url)
df = pd.read_sql('SELECT * FROM telco_churn_data', engine)

df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
df['TotalCharges'].fillna(df['TotalCharges'].median(), inplace=True)

le = LabelEncoder()
for column in df.select_dtypes(include=['object']).columns:
    if column != 'customerID': 
        df[column] = le.fit_transform(df[column])

X = df.drop(['Churn', 'customerID'], axis=1)
y = df['Churn']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

from sklearn.model_selection import GridSearchCV
param_grid = {
    'n_estimators': [100, 200],
    'learning_rate': [0.05, 0.1, 0.2],
    'max_depth': [3, 4, 5]
}
print("Starting Hyperparameter Tuning... this might take a minute.")


from imblearn.over_sampling import SMOTE


sm = SMOTE(random_state=42)
X_train_res, y_train_res = sm.fit_resample(X_train, y_train)

print(f"Original Churn count: {sum(y_train == 1)}")
print(f"Balanced Churn count: {sum(y_train_res == 1)}")


print("Starting Hyperparameter Tuning on balanced data...")
grid_search = GridSearchCV(XGBClassifier(random_state=42), param_grid, cv=3, scoring='f1')
grid_search.fit(X_train_res, y_train_res)

model = grid_search.best_estimator_
y_pred = model.predict(X_test)

print(f"Best Parameters: {grid_search.best_params_}")
print(classification_report(y_test, y_pred))

import shap

explainer = shap.Explainer(model.predict, X_train.iloc[:100])
shap_values = explainer(X_test.iloc[:100])

plt.figure(figsize=(10, 6))
shap.summary_plot(shap_values, X_test.iloc[:100], show=False)
plt.title("XAI Analysis: Feature Impact on Customer Churn")
plt.show()

df['Churn_Probability'] = model.predict_proba(X)[:, 1]

def assign_strategy(prob):
    if prob > 0.8: return 'High Risk: Personal Call & 20% Discount'
    if prob > 0.5: return 'Medium Risk: Targeted Email Campaign'
    return 'Low Risk: Standard Loyalty Program'

df['Retention_Strategy'] = df['Churn_Probability'].apply(assign_strategy)

df.to_sql('final_strategic_retention_dashboard', engine, if_exists='replace', index=False)
print("Major Project Pipeline Successful: Results live on Port 4321!")

import joblib
joblib.dump(model, 'final_xgboost_model.pkl')
joblib.dump(le, 'final_label_encoder.pkl')
print("Model and Encoder saved for the User Interface!")
