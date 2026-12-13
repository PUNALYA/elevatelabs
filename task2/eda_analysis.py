
# EXPLORATORY DATA ANALYSIS (EDA)
# Dataset: Titanic

# 1. Import Libraries

import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px

# Create output folders
os.makedirs("output", exist_ok=True)
os.makedirs("visualizations", exist_ok=True)

sns.set_theme(style="whitegrid")

# Function to save visualizations

def save_plot(filename):
    plt.tight_layout()
    plt.savefig(
        f"visualizations/{filename}",
        dpi=300,
        bbox_inches="tight"
    )
    plt.show()
    plt.close()

# 2. Load Dataset

df = pd.read_csv("dataset/Titanic-Dataset.csv")

print("\n--- Dataset Overview ---")
print(df.head())
print("\nShape:", df.shape)
print("\nData Types:\n", df.dtypes)
print("\nMissing Values:\n", df.isnull().sum())

# 3. Statistical Analysis

print("\n--- Descriptive Statistics ---")
print(df.describe(include="all"))

print("\nNumerical Columns:")
print(df.select_dtypes(include="number").columns.tolist())

print("\nCategorical Columns:")
print(df.select_dtypes(include="object").columns.tolist())

# Save statistical summary

with open("output/eda_summary.txt", "w") as file:
    file.write("EDA SUMMARY\n")
    file.write("\nDataset Shape:\n")
    file.write(str(df.shape))
    file.write("\n\nData Types:\n")
    file.write(str(df.dtypes))
    file.write("\n\nMissing Values:\n")
    file.write(str(df.isnull().sum()))
    file.write("\n\nDescriptive Statistics:\n")
    file.write(str(df.describe(include="all")))

# 4. Univariate Analysis

# Age Distribution

plt.figure(figsize=(8, 5))
sns.histplot(df["Age"].dropna(), bins=30, kde=True)
plt.title("Age Distribution")
plt.xlabel("Age")
plt.ylabel("Frequency")
save_plot("age_distribution.png")

# Passenger Gender Distribution

plt.figure(figsize=(6, 4))
sns.countplot(data=df, x="Sex")
plt.title("Passenger Gender Distribution")
save_plot("gender_distribution.png")

# Passenger Class Distribution

plt.figure(figsize=(6, 4))
sns.countplot(data=df, x="Pclass")
plt.title("Passenger Class Distribution")
save_plot("class_distribution.png")

# 5. Bivariate Analysis

# Survival by Gender

plt.figure(figsize=(7, 5))
sns.countplot(data=df, x="Sex", hue="Survived")
plt.title("Survival by Gender")
save_plot("survival_by_gender.png")

# Survival by Passenger Class

plt.figure(figsize=(7, 5))
sns.countplot(data=df, x="Pclass", hue="Survived")
plt.title("Survival by Passenger Class")
save_plot("survival_by_class.png")

# Age vs Fare

plt.figure(figsize=(8, 5))
sns.scatterplot(
    data=df,
    x="Age",
    y="Fare",
    hue="Survived"
)
plt.title("Age vs Fare")
save_plot("age_vs_fare.png")

# 6. Correlation Analysis

numeric_df = df.select_dtypes(include="number")

plt.figure(figsize=(10, 7))
sns.heatmap(
    numeric_df.corr(),
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)
plt.title("Feature Correlation Heatmap")
save_plot("correlation_heatmap.png")

# 7. Outlier Analysis

plt.figure(figsize=(8, 5))
sns.boxplot(data=df[["Age", "Fare"]])
plt.title("Outlier Detection")
save_plot("outlier_boxplot.png")

# 8. Interactive Visualization using Plotly

fig = px.scatter(
    df,
    x="Age",
    y="Fare",
    color="Survived",
    title="Interactive Age vs Fare Analysis",
    hover_data=["Sex", "Pclass"]
)

fig.write_html("visualizations/interactive_scatter.html")
fig.show()

# 9. Final Summary

print("\n--- EDA Summary ---")
print("Total Records:", df.shape[0])
print("Total Features:", df.shape[1])
print("Missing Values:", df.isnull().sum().sum())
print("Duplicate Records:", df.duplicated().sum())

print("\nEDA Completed Successfully!")
print("Visualizations saved in the visualizations folder.")
print("Statistical summary saved in the output folder.")