# Task 3: Linear Regression

## Project Overview

This project focuses on implementing Simple Linear Regression and Multiple Linear Regression using Python and Scikit-learn.

The objective is to understand how regression models work, analyze relationships between independent and dependent variables, and predict house prices based on different housing features.

The House Price Prediction dataset is used to train and evaluate both regression models.

## Objectives

- Understand the concept of Linear Regression.
- Implement Simple Linear Regression using a single independent variable.
- Implement Multiple Linear Regression using multiple independent variables.
- Split the dataset into training and testing sets.
- Train regression models using Scikit-learn.
- Predict house prices using trained models.
- Evaluate model performance using regression metrics.
- Visualize actual and predicted values.
- Compare the performance of both regression models.

## Dataset

**Dataset Name:** House Price Prediction Dataset

**Source:** Kaggle

[Download House Price Prediction Dataset](https://www.kaggle.com/datasets/yasserh/housing-prices-dataset)

The dataset contains housing information such as:

- Area
- Number of bedrooms
- Number of bathrooms
- Number of stories
- Parking spaces
- House price (target variable)

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Programming language |
| Pandas | Dataset loading and manipulation |
| Scikit-learn | Building and evaluating regression models |
| Matplotlib | Data visualization |
| NumPy | Numerical operations |

## Project Workflow

### 1. Dataset Loading and Exploration
- Imported the dataset using Pandas.
- Examined the first few records.
- Checked dataset dimensions and missing values.
- Generated descriptive statistics.

### 2. Simple Linear Regression
- Selected Area as the independent variable.
- Selected Price as the dependent variable.
- Split the dataset into training and testing sets.
- Trained a Simple Linear Regression model.
- Predicted house prices using the trained model.
- Visualized the actual values and regression line.

### 3. Multiple Linear Regression
- Selected multiple independent variables:
  - Area
  - Bedrooms
  - Bathrooms
  - Stories
  - Parking
- Used Price as the target variable.
- Trained a Multiple Linear Regression model.
- Predicted house prices using multiple features.

### 4. Model Evaluation

Evaluated both regression models using the following metrics:

| Metric | Description |
|---|---|
| MAE | Measures the average absolute prediction error. |
| MSE | Measures the average squared prediction error. |
| RMSE | Represents prediction error in the original target units. |
| R² Score | Measures how well the model explains variations in house prices. |

### 5. Data Visualization
Generated visualizations to understand model performance:

- Simple Linear Regression plot.
- Actual vs Predicted house prices.
- Multiple Regression feature coefficients.

### 6. Model Comparison
- Compared the performance of Simple and Multiple Linear Regression.
- Examined their R² scores and prediction errors.
- Identified which model performed better on the test dataset.

## Project Structure

```text
Linear-Regression-Internship/
│
├── dataset/
│   └── Housing.csv
│
├── visualizations/
│   ├── simple_regression.png
│   ├── multiple_regression.png
│   └── feature_coefficients.png
│
├── output/
│   ├── predictions.csv
│   └── model_metrics.txt
│
├── linear_regression.py
├── requirements.txt
└── README.md
```
### 4. Add the Dataset

Download the House Price Prediction dataset from Kaggle and place the `Housing.csv` file inside the `dataset` folder.

### 5. Run the Python Script

```bash
python linear_regression.py
```

## Generated Outputs

The project automatically generates the following files:

**Visualizations:**
- `simple_regression.png`
- `multiple_regression.png`
- `feature_coefficients.png`

**Analysis Results:**
- `predictions.csv` – Contains actual and predicted house prices.
- `model_metrics.txt` – Contains evaluation metrics for both regression models.

## Conclusion

This project demonstrates the implementation of Simple and Multiple Linear Regression for house price prediction.

Simple Linear Regression uses one independent variable, while Multiple Linear Regression uses several independent variables to make predictions.

The comparison of both models helps understand the impact of additional features on prediction performance and provides practical knowledge of regression techniques and model evaluation.

---