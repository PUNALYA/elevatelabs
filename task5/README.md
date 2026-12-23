
# Task 5: Decision Trees and Random Forests

## Project Overview

This project demonstrates the implementation of tree-based machine learning algorithms using Python and Scikit-learn.

The objective is to understand and implement Decision Trees and Random Forests for both classification and regression tasks.

Two datasets are used:
- **Heart Disease Dataset:** To predict the presence of heart disease using classification models.
- **Housing Dataset:** To predict house prices using regression models.

The project also uses Graphviz to visualize Decision Trees and understand how the models make predictions.

## Objectives

- Understand the working of Decision Tree algorithms.
- Understand the working of Random Forest algorithms.
- Implement classification models using Decision Trees and Random Forests.
- Implement regression models using Decision Trees and Random Forests.
- Train and evaluate machine learning models.
- Compare the performance of different tree-based algorithms.
- Visualize Decision Trees using Graphviz.
- Identify important features using feature importance scores.

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Scikit-learn
- Graphviz

## Datasets

### 1. Heart Disease Dataset

**Source:** [Kaggle – Heart Disease Dataset](https://www.kaggle.com/datasets/johnsmith88/heart-disease-dataset)

**File:** `heart.csv`

The dataset contains medical attributes used to predict the presence of heart disease.

The target variable represents two classes:

- **0:** No Heart Disease
- **1:** Heart Disease

The dataset is used for classification.

### 2. Housing Dataset

**Source:** Housing Dataset used in Task 3 – Linear Regression.

**File:** `Housing.csv`

The dataset contains housing-related information such as:

- Area
- Number of Bedrooms
- Number of Bathrooms
- Number of Stories
- Parking Availability
- House Price

The dataset is used for regression to predict house prices.

## Machine Learning Models

This project implements four models.

| Model | Dataset | Task |
|---|---|---|
| Decision Tree Classifier | Heart Disease | Classification |
| Random Forest Classifier | Heart Disease | Classification |
| Decision Tree Regressor | Housing | Regression |
| Random Forest Regressor | Housing | Regression |

## Implementation Workflow

### 1. Data Loading and Exploration

- Load datasets using Pandas.
- Examine dataset shape and columns.
- Identify missing values.
- Remove duplicate records from the Heart Disease dataset.

### 2. Data Preprocessing

- Separate input features and target variables.
- Handle missing numerical values using median imputation.
- Prepare datasets for training and testing.

### 3. Train-Test Splitting

- Split the datasets into 80% training data and 20% testing data.
- Use random_state=42 for reproducibility.
- Apply stratified sampling for classification to maintain class distribution.

### 4. Decision Tree Models

Decision Trees use a tree-like structure to make predictions by splitting data based on feature conditions.

Two Decision Tree models are implemented:

- Decision Tree Classifier for heart disease prediction.
- Decision Tree Regressor for house price prediction.

### 5. Random Forest Models

Random Forest is an ensemble learning algorithm that combines multiple Decision Trees to improve prediction performance.

Two Random Forest models are implemented:

- Random Forest Classifier for heart disease prediction.
- Random Forest Regressor for house price prediction.

### 6. Model Evaluation

**Classification Metrics:**

- Accuracy: Measures the overall correctness of predictions.
- Precision: Measures how many predicted positive cases are actually positive.
- Recall: Measures how many actual positive cases are correctly identified.
- F1 Score: Represents the balance between precision and recall.
- Confusion Matrix: Displays correct and incorrect classifications.

**Regression Metrics:**

- MAE (Mean Absolute Error): Measures the average absolute prediction error.
- MSE (Mean Squared Error): Measures the average squared prediction error.
- RMSE (Root Mean Squared Error): Measures prediction error in the target variable's units.
- R² Score: Measures how well the model explains variations in the target variable.

### 7. Decision Tree Visualization

Graphviz is used to visualize the structure of Decision Trees.

The project generates:
- Decision Tree Classifier visualization.
- Decision Tree Regressor visualization.

Matplotlib is also used to generate model comparison charts, confusion matrices, and feature importance visualizations.

### 8. Feature Importance

Random Forest feature importance is used to identify which input features contribute most to the model's predictions.

## Project Structure

```text
Decision-Trees-and-Random-Forests/
│
├── dataset/
│   ├── heart.csv
│   └── Housing.csv
│
├── visualizations/
│   ├── decision_tree_classifier.png
│   ├── decision_tree_classifier_graphviz.png
│   ├── decision_tree_regressor.png
│   ├── decision_tree_regressor_graphviz.png
│   ├── decision_tree_classifier_confusion_matrix.png
│   ├── random_forest_classifier_confusion_matrix.png
│   ├── classification_comparison.png
│   ├── classification_feature_importance.png
│   ├── regression_comparison.png
│   └── regression_feature_importance.png
│
├── output/
│   ├── classification_metrics.csv
│   ├── classification_predictions.csv
│   ├── regression_metrics.csv
│   └── regression_predictions.csv
│
├── decision_trees_random_forests.py
├── requirements.txt
└── README.md
```

## Installation and Execution

### 1. Clone the Repository

```bash
git clone <your-repository-url>
```

### 2. Navigate to the Project Folder

```bash
cd Decision-Trees-and-Random-Forests
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Install Graphviz

Download and install Graphviz from its official website:

https://graphviz.org/download/

Verify the installation:

```bash
dot -V
```

### 5. Add the Datasets

Place the downloaded `heart.csv` and the previously used `Housing.csv` files inside the `dataset` folder.

### 6. Run the Python Script

```bash
python decision_trees_random_forests.py
```

The evaluation results, predictions, and visualizations will be saved in their respective folders.

## Output Files

| File | Description |
|---|---|
| classification_metrics.csv | Classification performance metrics |
| classification_predictions.csv | Actual and predicted heart disease labels |
| regression_metrics.csv | Regression performance metrics |
| regression_predictions.csv | Actual and predicted house prices |

## Visualizations

The project generates the following visualizations:

1. Decision Tree Classifier.
2. Decision Tree Regressor.
3. Graphviz Decision Tree diagrams.
4. Classification Confusion Matrices.
5. Classification Model Comparison.
6. Classification Feature Importance.
7. Regression Model Comparison.
8. Regression Feature Importance.

## Learning Outcomes

- Understood tree-based machine learning algorithms.
- Learned the difference between Decision Trees and Random Forests.
- Implemented classification and regression models.
- Gained experience with model training and evaluation.
- Learned to visualize Decision Trees using Graphviz.
- Understood feature importance in Random Forests.
- Compared the performance of different machine learning models.

## Conclusion

This project demonstrates the implementation of Decision Trees and Random Forests for classification and regression tasks.

Using the Heart Disease and Housing datasets, the project provides practical experience in data preprocessing, model development, performance evaluation, feature importance analysis, and tree visualization using Python and Scikit-learn.

**Note:** The Heart Disease model is developed for educational purposes only and is not intended for actual medical diagnosis.
