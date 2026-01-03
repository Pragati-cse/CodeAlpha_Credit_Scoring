# ================================
# Credit Scoring ML Project (Synthetic Data)
# ================================

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report, roc_auc_score

# 1. Generate synthetic dataset
np.random.seed(42)
n_samples = 1000

data = pd.DataFrame({
    'Age': np.random.randint(18, 70, size=n_samples),
    'Income': np.random.randint(20000, 100000, size=n_samples),
    'LoanAmount': np.random.randint(1000, 50000, size=n_samples),
    'CreditScore': np.random.randint(300, 850, size=n_samples),
    'NumOfDependents': np.random.randint(0, 5, size=n_samples),
    'ExistingLoans': np.random.randint(0, 5, size=n_samples),
})

# 2. Create target (0 = Bad, 1 = Good)
# Simple rule-based generation for demo purposes
data['Class'] = np.where(
    (data['Income'] > 40000) & (data['CreditScore'] > 600) & (data['ExistingLoans'] <= 2),
    1, 0
)

print("Sample of generated dataset:")
print(data.head())

# 3. Split into features and target
X = data.drop('Class', axis=1)
y = data['Class']

# 4. Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 5. Feature scaling
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 6. Logistic Regression
lr = LogisticRegression(max_iter=1000)
lr.fit(X_train_scaled, y_train)
lr_pred = lr.predict(X_test_scaled)

print("\nLogistic Regression Results")
print("Accuracy:", accuracy_score(y_test, lr_pred))
print("Confusion Matrix:\n", confusion_matrix(y_test, lr_pred))
print(classification_report(y_test, lr_pred))
print("ROC-AUC:", roc_auc_score(y_test, lr.predict_proba(X_test_scaled)[:,1]))

# 7. Random Forest
rf = RandomForestClassifier(n_estimators=100, random_state=42)
rf.fit(X_train, y_train)
rf_pred = rf.predict(X_test)

print("\nRandom Forest Results")
print("Accuracy:", accuracy_score(y_test, rf_pred))
print("Confusion Matrix:\n", confusion_matrix(y_test, rf_pred))
print(classification_report(y_test, rf_pred))
print("ROC-AUC:", roc_auc_score(y_test, rf.predict_proba(X_test)[:,1]))