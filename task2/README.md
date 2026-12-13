# Task 2: Exploratory Data Analysis (EDA)

## Project Overview

This project focuses on performing Exploratory Data Analysis (EDA) on the Titanic dataset using Python. The objective is to understand the dataset through statistical analysis and data visualization, identify patterns and relationships between variables, and discover potential outliers.

EDA helps in understanding the structure and characteristics of data before applying machine learning or other analytical techniques.

## Objectives

- Understand the dataset structure, features, and data types.
- Identify missing values and duplicate records.
- Perform descriptive statistical analysis.
- Analyze numerical and categorical variables.
- Identify patterns and relationships between features.
- Visualize data distributions and correlations.
- Detect potential outliers using boxplots.
- Create interactive visualizations using Plotly.

## Dataset

**Dataset Name:** Titanic Dataset

**Source:** Kaggle

[Download Titanic Dataset](https://www.kaggle.com/datasets/yasserh/titanic-dataset)

The dataset contains passenger information such as age, gender, passenger class, fare, and survival status.

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Programming language |
| Pandas | Data loading and analysis |
| Matplotlib | Data visualization |
| Seaborn | Statistical visualization |
| Plotly | Interactive visualizations |

## Project Workflow

### 1. Dataset Loading and Exploration
- Imported the Titanic dataset using Pandas.
- Examined the first few records.
- Checked dataset dimensions and column data types.
- Identified missing values and duplicates.

### 2. Statistical Analysis
- Generated descriptive statistics.
- Analyzed numerical and categorical features.
- Examined the distribution of dataset variables.

### 3. Univariate Analysis
Analyzed individual variables using visualizations:
- Age distribution using histograms.
- Gender distribution using count plots.
- Passenger class distribution using count plots.

### 4. Bivariate Analysis
Explored relationships between two variables:
- Survival by gender.
- Survival by passenger class.
- Relationship between age and fare.

### 5. Correlation Analysis
- Calculated correlations between numerical features.
- Created a correlation heatmap to understand relationships between variables.

### 6. Outlier Analysis
- Used boxplots to visualize potential outliers.
- Examined unusual values in numerical features such as Age and Fare.

### 7. Interactive Visualization
- Used Plotly to create an interactive scatter plot.
- Explored the relationship between passenger age, fare, and survival status.

## Project Structure

```text
EDA-Internship/
│
├── dataset/
│   └── Titanic-Dataset.csv
│
├── visualizations/
│   ├── age_distribution.png
│   ├── gender_distribution.png
│   ├── class_distribution.png
│   ├── survival_by_gender.png
│   ├── survival_by_class.png
│   ├── age_vs_fare.png
│   ├── correlation_heatmap.png
│   ├── outlier_boxplot.png
│   └── interactive_scatter.html
│
├── output/
│   └── eda_summary.txt
│
├── eda_analysis.py
├── requirements.txt
└── README.md
```

## Installation and Execution

### 1. Clone the Repository

```bash
git clone <your-repository-url>
```

### 2. Navigate to the Project Directory

```bash
cd EDA-Internship
```

### 3. Install Required Libraries

```bash
pip install -r requirements.txt
```

### 4. Add the Dataset

Download the Titanic dataset from Kaggle and place the CSV file inside the `dataset` folder.

### 5. Run the Python Script

```bash
python eda_analysis.py
```

## Generated Outputs

The project automatically generates:

**Visualizations:**
- Age distribution histogram.
- Gender distribution chart.
- Passenger class distribution chart.
- Survival analysis charts.
- Age vs Fare scatter plot.
- Feature correlation heatmap.
- Outlier detection boxplot.
- Interactive Plotly scatter plot.

**Statistical Output:**
- Dataset dimensions.
- Data types.
- Missing value summary.
- Descriptive statistics.
- Duplicate record count.

All generated visualizations are stored in the `visualizations` folder, and the statistical summary is stored in the `output` folder.

## Conclusion

This project demonstrates how Exploratory Data Analysis can be used to understand a dataset through statistical techniques and visualizations. By analyzing the Titanic dataset, patterns, relationships, feature distributions, and potential outliers can be identified.

The analysis provides a foundation for further data preprocessing, feature engineering, and machine learning tasks.

---

**Internship Task:** Task 2 – Exploratory Data Analysis (EDA)  
**Dataset:** Titanic Dataset  
**Language:** Python