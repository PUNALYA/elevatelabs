
# TASK 4: CLASSIFICATION WITH LOGISTIC REGRESSION
# Dataset: Breast Cancer Wisconsin

# 1. Import Libraries

import os
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    ConfusionMatrixDisplay
)

# Create folders
os.makedirs("output", exist_ok=True)
os.makedirs("visualizations", exist_ok=True)


# 2. Load Dataset

df = pd.read_csv("dataset/data.csv")

print("\n--- Dataset Overview ---")
print(df.head())
print("\nShape:", df.shape)
print("\nMissing Values:\n", df.isnull().sum())

# Drop unnecessary columns
df.drop(columns=["id", "Unnamed: 32"], errors="ignore", inplace=True)

# Remove missing values if any
df.dropna(inplace=True)


# 3. Prepare Features and Target

X = df.drop("diagnosis", axis=1)
y = df["diagnosis"].map({"M": 1, "B": 0})

print("\nDiagnosis Distribution:")
print(y.value_counts())

# Split dataset

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)


# 4. Feature Scaling

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)


# 5. Train Logistic Regression

model = LogisticRegression(max_iter=1000)

model.fit(X_train, y_train)

# Predictions

y_pred = model.predict(X_test)


# 6. Model Evaluation

accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)

print("\n--- Model Evaluation ---")
print("Accuracy:", accuracy)
print("Precision:", precision)
print("Recall:", recall)
print("F1 Score:", f1)

print("\nClassification Report:")
print(classification_report(
    y_test, y_pred,
    target_names=["Benign", "Malignant"]
))


# 7. Confusion Matrix

cm = confusion_matrix(y_test, y_pred)

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["Benign", "Malignant"]
)

disp.plot(cmap="Blues")
plt.title("Logistic Regression Confusion Matrix")
plt.tight_layout()
plt.savefig("visualizations/confusion_matrix.png", dpi=300)
plt.show()
plt.close()


# 8. Model Performance Visualization

metrics = {
    "Accuracy": accuracy,
    "Precision": precision,
    "Recall": recall,
    "F1 Score": f1
}

plt.figure(figsize=(8, 5))
plt.bar(metrics.keys(), metrics.values())
plt.ylim(0, 1.1)
plt.ylabel("Score")
plt.title("Logistic Regression Performance")
plt.tight_layout()
plt.savefig("visualizations/model_performance.png", dpi=300)
plt.show()
plt.close()


# 9. Save Predictions

results = pd.DataFrame({
    "Actual Diagnosis": y_test.map({
        0: "Benign", 1: "Malignant"
    }).values,
    "Predicted Diagnosis": pd.Series(
        y_pred, index=y_test.index
    ).map({
        0: "Benign", 1: "Malignant"
    }).values
})

results.to_csv("output/predictions.csv", index=False)


# 10. Save Evaluation Metrics

with open("output/model_metrics.txt", "w") as file:
    file.write("LOGISTIC REGRESSION RESULTS\n")
    file.write(f"Accuracy: {accuracy:.4f}\n")
    file.write(f"Precision: {precision:.4f}\n")
    file.write(f"Recall: {recall:.4f}\n")
    file.write(f"F1 Score: {f1:.4f}\n")

    file.write("\nClassification Report:\n")
    file.write(classification_report(
        y_test, y_pred,
        target_names=["Benign", "Malignant"]
    ))

# Final Summary

print("\n--- Final Results ---")
print("Training Records:", len(X_train))
print("Testing Records:", len(X_test))
print("Accuracy:", round(accuracy * 100, 2), "%")

print("\nLogistic Regression Completed Successfully!")
