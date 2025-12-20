Bank Loan Prediction Model
📌 Project Description
A Machine Learning model that predicts loan approval/rejection decisions. Uses Random Forest algorithm to determine customers' loan eligibility based on financial and demographic data.

🛠 Technologies Used
Python 3.x

Pandas / NumPy

Scikit-learn

Matplotlib / Seaborn

Joblib

📊 Dataset
loan_approval_dataset.csv (4,269 records)

13 columns: Demographic, financial, and credit information

Target variable: loan_status (1=Approved, 0=Rejected)

🔄 Workflow
1. Data Preparation
python
# Data cleaning
df.columns = df.columns.str.strip()
df["loan_status"] = df["loan_status"].replace({" Approved":1, " Rejected":0})
df["self_employed"] = df["self_employed"].replace({"No":0, "Yes":1})
df["education"] = df["education"].replace({"Graduate":1, "Not Graduate":0})
2. Model Building
python
X = df.drop(["loan_id", "loan_status"], axis=1)
y = df["loan_status"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.1, random_state=2)

model = RandomForestClassifier(random_state=2)
model.fit(X_train, y_train)
3. Model Evaluation
python
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)  # ~90-95%
print(classification_report(y_test, y_pred))
📈 Key Results
Feature Importance (Top 5):
cibil_score - Credit rating score

income_annum - Annual income

loan_amount - Loan amount requested

bank_asset_value - Bank assets value

loan_term - Loan repayment term

Visualizations:
Loan status by education level

Distribution by self-employment status

Confusion Matrix heatmap

Feature importance bar chart

💾 Save/Load Model
python
# Save model
joblib.dump(model, 'loan_model.pkl')

# Load model
model = joblib.load('loan_model.pkl')

# Make predictions
prediction = model.predict(new_data)  # 1=Approved, 0=Rejected
🎯 Use Cases
✅ Bank Officers: Quick loan application assessment
✅ Risk Managers: Credit risk analysis
✅ Customers: Estimate loan eligibility probability

⚠️ Limitations
Relatively small dataset (4,269 records)

Limited to specific region/time period

Lacks additional demographic features

📁 Files Structure
text
bank_kredit_py.py           # Main source code
loan_approval_dataset.csv   # Original dataset
loan_model.pkl             # Trained model file
kredit_malumot.csv         # Cleaned/preprocessed data
🔧 Installation
bash
pip install pandas scikit-learn matplotlib seaborn joblib
📞 Support
Open an issue for bugs or feature requests, or submit a PR to the repository.

*Model Accuracy: 90-95% | Version: 1.0*
