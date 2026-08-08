# ============================================================
# Week 12 - Activity 1
# Student Vignesh Shanmugam
# Predict Students' Dropout and Academic Success
# ============================================================

# 1. Import libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from ucimlrepo import fetch_ucirepo

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

# ============================================================
# 2. Load the UCI dataset
# ============================================================

dataset = fetch_ucirepo(id=697)

X = dataset.data.features
y = dataset.data.targets

print("Dataset loaded successfully")
print("Features:", X.shape)
print("Target:", y.shape)

# Combine X and y for easier cleaning
df = pd.concat([X, y], axis=1)

print("\nFirst five rows:")
display(df.head())

# ============================================================
# 3. Data inspection
# ============================================================

print("\nDataset information:")
print(df.info())

print("\nMissing values:")
print(df.isnull().sum().sum())

print("\nDuplicate rows:")
print(df.duplicated().sum())

print("\nTarget distribution:")
print(df["Target"].value_counts())

# ============================================================
# 4. Data cleaning
# ============================================================

# Remove duplicate records
df = df.drop_duplicates()

# Check missing values
# UCI reports no missing values, but we check again
if df.isnull().sum().sum() > 0:
    df = df.dropna()

print("\nDataset shape after cleaning:", df.shape)

# ============================================================
# 5. Separate features and target
# ============================================================

X = df.drop("Target", axis=1)
y = df["Target"]

print("\nFeatures:", X.shape)
print("Target classes:")
print(y.unique())

# ============================================================
# 6. Train-test split
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining records:", X_train.shape[0])
print("Testing records:", X_test.shape[0])

# ============================================================
# 7. Feature scaling
# ============================================================

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ============================================================
# 8. Build Logistic Regression model
# ============================================================

model = LogisticRegression(
    max_iter=2000,
    class_weight="balanced"
)

model.fit(X_train_scaled, y_train)

# ============================================================
# 9. Make predictions
# ============================================================

y_pred = model.predict(X_test_scaled)

# ============================================================
# 10. Evaluate model
# ============================================================

accuracy = accuracy_score(y_test, y_pred)

print("\nModel Accuracy:")
print(f"{accuracy:.2%}")

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# ============================================================
# 11. Confusion Matrix
# ============================================================

cm = confusion_matrix(y_test, y_pred)

print("\nConfusion Matrix:")
print(cm)

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=model.classes_
)

disp.plot()
plt.title("Student Academic Success Prediction")
plt.show()

# ============================================================
# 12. Feature importance
# ============================================================

importance = pd.DataFrame({
    "Feature": X.columns,
    "Importance": np.abs(model.coef_).mean(axis=0)
})

importance = importance.sort_values(
    by="Importance",
    ascending=False
)

print("\nTop 15 Important Features:")
display(importance.head(15))

# ============================================================
# 13. Visualise important features
# ============================================================

plt.figure(figsize=(10, 6))

plt.barh(
    importance.head(10)["Feature"][::-1],
    importance.head(10)["Importance"][::-1]
)

plt.xlabel("Importance")
plt.ylabel("Feature")
plt.title("Top 10 Features for Predicting Academic Success")
plt.tight_layout()
plt.show()