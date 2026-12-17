
# Task 4: Classification with Logistic Regression

## Project Overview

This project implements a **Logistic Regression Classification Model** using Python and Scikit-learn. The objective is to build a binary classification model that predicts whether a breast cancer diagnosis is **Benign (B)** or **Malignant (M)** based on numerical features.

The project uses the Breast Cancer Wisconsin Diagnostic Dataset and evaluates the model using standard classification metrics.

## Objectives

- Understand the working of Logistic Regression.
- Load and explore the dataset using Pandas.
- Preprocess the dataset by removing unnecessary columns.
- Split the dataset into training and testing sets.
- Standardize numerical features using StandardScaler.
- Train a Logistic Regression classification model.
- Evaluate model performance using classification metrics.
- Visualize the results using Matplotlib.

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib

## Dataset

**Dataset:** Breast Cancer Wisconsin Diagnostic Dataset

**File:** `data.csv`

The dataset contains 569 records with 30 numerical features used to classify breast cancer diagnoses.

The target column is `diagnosis`, which contains two classes:

- **B – Benign:** Non-cancerous diagnosis.
- **M – Malignant:** Cancerous diagnosis.

The `id` column and the empty `Unnamed: 32` column are removed during preprocessing.

## Project Structure

```text
Logistic-Regression-Internship/
│
├── dataset/
│   └── data.csv
│
├── visualizations/
│   ├── confusion_matrix.png
│   └── model_performance.png
│
├── output/
│   ├── predictions.csv
│   └── model_metrics.txt
│
├── logistic_regression.py
├── requirements.txt
└── README.md
```

## Implementation Workflow

### 1. Data Loading and Exploration
- Load the dataset using Pandas.
- Examine the dataset shape, columns, and data types.
- Identify missing values.

### 2. Data Preprocessing
- Remove unnecessary identifier and empty columns.
- Separate input features and target variable.
- Encode diagnosis labels:
  - Malignant (M) → 1
  - Benign (B) → 0

### 3. Train-Test Splitting
- Split the dataset into 80% training data and 20% testing data.
- Use stratified sampling to maintain class distribution.

### 4. Feature Scaling
- Apply StandardScaler to standardize numerical features.
- Fit the scaler only on training data and transform both training and testing data.

### 5. Model Training
- Implement Logistic Regression using Scikit-learn.
- Train the model using the training dataset.
- Predict diagnosis classes using the testing dataset.

### 6. Model Evaluation

Evaluate the model using the following metrics:

- **Accuracy:** Measures the overall correctness of predictions.
- **Precision:** Measures how many predicted malignant cases are actually malignant.
- **Recall:** Measures how many actual malignant cases are correctly identified.
- **F1 Score:** Represents the balance between precision and recall.
- **Confusion Matrix:** Displays correct and incorrect classifications.

## Visualizations

The project generates the following visualizations:

1. **Confusion Matrix:** Displays the classification results for Benign and Malignant cases.
2. **Model Performance:** Compares Accuracy, Precision, Recall, and F1 Score.

## Output Files

The program generates:

| File | Description |
|---|---|
| `predictions.csv` | Actual and predicted diagnosis labels |
| `model_metrics.txt` | Evaluation metrics and classification report |
| `confusion_matrix.png` | Confusion matrix visualization |
| `model_performance.png` | Model performance comparison chart |


### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Add the Dataset

Place the downloaded `data.csv` file inside the `dataset` folder.

### 5. Run the Python Script

```bash
python logistic_regression.py
```

The output files and visualizations will be generated in their respective folders.

## Learning Outcomes

- Gained practical experience with Logistic Regression.
- Understood binary classification and supervised learning.
- Learned data preprocessing and feature standardization.
- Applied training and testing techniques.
- Evaluated classification models using performance metrics.
- Developed visualizations to interpret model predictions.

## Conclusion

This project demonstrates the implementation of Logistic Regression for binary classification using the Breast Cancer Wisconsin Diagnostic Dataset. It provides practical experience in data preprocessing, model training, evaluation, and visualization using Python and Scikit-learn.

**Note:** This project is developed for educational and internship purposes only. It is not intended for actual medical diagnosis.
