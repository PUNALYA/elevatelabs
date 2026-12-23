
# TASK 5: DECISION TREES AND RANDOM FORESTS
# Classification: Heart Disease Dataset
# Regression: Housing Dataset

import os
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.tree import (
    DecisionTreeClassifier,
    DecisionTreeRegressor,
    export_graphviz,
    plot_tree
)
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
    classification_report,
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

import graphviz

# Create output folders
os.makedirs("output", exist_ok=True)
os.makedirs("visualizations", exist_ok=True)

# =====================================================
# PART 1: CLASSIFICATION - HEART DISEASE DATASET
# =====================================================

print("\n========== HEART DISEASE CLASSIFICATION ==========")

df = pd.read_csv("dataset/heart.csv")

print("\nDataset Overview:")
print(df.head())
print("\nDataset Shape:", df.shape)
print("\nMissing Values:\n", df.isnull().sum())

# Remove duplicate records
df.drop_duplicates(inplace=True)

# Separate features and target
X = df.drop("target", axis=1)
y = df["target"]

# Handle any missing values
X = X.fillna(X.median(numeric_only=True))

# Split dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Define classification models
classification_models = {
    "Decision Tree Classifier": DecisionTreeClassifier(
        max_depth=5,
        random_state=42
    ),
    "Random Forest Classifier": RandomForestClassifier(
        n_estimators=100,
        random_state=42
    )
}

classification_results = []
predictions = {}

# Train and evaluate classification models
for name, model in classification_models.items():

    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    predictions[name] = y_pred

    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, zero_division=0)
    recall = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)

    classification_results.append({
        "Model": name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1
    })

    print(f"\n{name}")
    print("Accuracy:", round(accuracy, 4))
    print("Precision:", round(precision, 4))
    print("Recall:", round(recall, 4))
    print("F1 Score:", round(f1, 4))

    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, zero_division=0))

    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred)

    disp = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=["No Disease", "Heart Disease"]
    )

    disp.plot(cmap="Blues")
    plt.title(f"{name} - Confusion Matrix")
    plt.tight_layout()

    filename = name.lower().replace(" ", "_")
    plt.savefig(
        f"visualizations/{filename}_confusion_matrix.png",
        dpi=300
    )
    plt.close()

# Save classification metrics
classification_df = pd.DataFrame(classification_results)
classification_df.to_csv(
    "output/classification_metrics.csv",
    index=False
)

# Save classification predictions
prediction_df = pd.DataFrame({
    "Actual": y_test.values,
    "Decision Tree Prediction": predictions[
        "Decision Tree Classifier"
    ],
    "Random Forest Prediction": predictions[
        "Random Forest Classifier"
    ]
})

prediction_df.to_csv(
    "output/classification_predictions.csv",
    index=False
)

# Compare classification accuracy
plt.figure(figsize=(8, 5))
plt.bar(
    classification_df["Model"],
    classification_df["Accuracy"]
)
plt.ylim(0, 1.1)
plt.ylabel("Accuracy")
plt.title("Classification Model Comparison")
plt.xticks(rotation=10)
plt.tight_layout()
plt.savefig(
    "visualizations/classification_comparison.png",
    dpi=300
)
plt.close()

# Random Forest feature importance
rf_classifier = classification_models["Random Forest Classifier"]

importance = pd.Series(
    rf_classifier.feature_importances_,
    index=X.columns
).sort_values(ascending=True)

plt.figure(figsize=(9, 6))
importance.plot(kind="barh")
plt.xlabel("Feature Importance")
plt.title("Random Forest - Heart Disease Feature Importance")
plt.tight_layout()
plt.savefig(
    "visualizations/classification_feature_importance.png",
    dpi=300
)
plt.close()

# Visualize Decision Tree using Matplotlib
plt.figure(figsize=(22, 12))
plot_tree(
    classification_models["Decision Tree Classifier"],
    feature_names=X.columns,
    class_names=["No Disease", "Heart Disease"],
    filled=True,
    rounded=True,
    fontsize=7
)
plt.title("Decision Tree Classifier")
plt.savefig(
    "visualizations/decision_tree_classifier.png",
    dpi=300
)
plt.close()

# Export classification tree using Graphviz
dot_data = export_graphviz(
    classification_models["Decision Tree Classifier"],
    out_file=None,
    feature_names=X.columns,
    class_names=["No Disease", "Heart Disease"],
    filled=True,
    rounded=True,
    special_characters=True
)

graph = graphviz.Source(dot_data)
graph.render(
    "visualizations/decision_tree_classifier_graphviz",
    format="png",
    cleanup=True
)

# =====================================================
# PART 2: REGRESSION - HOUSING DATASET
# =====================================================

print("\n========== HOUSING PRICE REGRESSION ==========")

housing = pd.read_csv("dataset/Housing.csv")

print("\nHousing Dataset Overview:")
print(housing.head())
print("\nDataset Shape:", housing.shape)

# Select input features and target
regression_features = [
    "area",
    "bedrooms",
    "bathrooms",
    "stories",
    "parking"
]

X_reg = housing[regression_features]
y_reg = housing["price"]

# Handle missing values
X_reg = X_reg.fillna(X_reg.median(numeric_only=True))
valid_rows = y_reg.notna()
X_reg = X_reg.loc[valid_rows]
y_reg = y_reg.loc[valid_rows]

# Split the dataset
X_train_reg, X_test_reg, y_train_reg, y_test_reg = train_test_split(
    X_reg,
    y_reg,
    test_size=0.2,
    random_state=42
)

# Define regression models
regression_models = {
    "Decision Tree Regressor": DecisionTreeRegressor(
        max_depth=5,
        random_state=42
    ),
    "Random Forest Regressor": RandomForestRegressor(
        n_estimators=100,
        random_state=42
    )
}

regression_results = []
regression_predictions = {}

# Train and evaluate regression models
for name, model in regression_models.items():

    model.fit(X_train_reg, y_train_reg)
    y_pred_reg = model.predict(X_test_reg)

    regression_predictions[name] = y_pred_reg

    mae = mean_absolute_error(y_test_reg, y_pred_reg)
    mse = mean_squared_error(y_test_reg, y_pred_reg)
    rmse = mse ** 0.5
    r2 = r2_score(y_test_reg, y_pred_reg)

    regression_results.append({
        "Model": name,
        "MAE": mae,
        "MSE": mse,
        "RMSE": rmse,
        "R2 Score": r2
    })

    print(f"\n{name}")
    print("MAE:", round(mae, 2))
    print("MSE:", round(mse, 2))
    print("RMSE:", round(rmse, 2))
    print("R2 Score:", round(r2, 4))

# Save regression metrics
regression_df = pd.DataFrame(regression_results)
regression_df.to_csv(
    "output/regression_metrics.csv",
    index=False
)

# Save regression predictions
regression_prediction_df = pd.DataFrame({
    "Actual Price": y_test_reg.values,
    "Decision Tree Prediction": regression_predictions[
        "Decision Tree Regressor"
    ],
    "Random Forest Prediction": regression_predictions[
        "Random Forest Regressor"
    ]
})

regression_prediction_df.to_csv(
    "output/regression_predictions.csv",
    index=False
)

# Actual vs predicted comparison
plt.figure(figsize=(8, 6))
plt.scatter(
    y_test_reg,
    regression_predictions["Decision Tree Regressor"],
    label="Decision Tree",
    alpha=0.7
)
plt.scatter(
    y_test_reg,
    regression_predictions["Random Forest Regressor"],
    label="Random Forest",
    alpha=0.7
)

plt.xlabel("Actual House Price")
plt.ylabel("Predicted House Price")
plt.title("Actual vs Predicted House Prices")
plt.legend()
plt.tight_layout()
plt.savefig(
    "visualizations/regression_comparison.png",
    dpi=300
)
plt.close()

# Random Forest regression feature importance
rf_regressor = regression_models["Random Forest Regressor"]

reg_importance = pd.Series(
    rf_regressor.feature_importances_,
    index=regression_features
).sort_values(ascending=True)

plt.figure(figsize=(8, 5))
reg_importance.plot(kind="barh")
plt.xlabel("Feature Importance")
plt.title("Random Forest - Housing Feature Importance")
plt.tight_layout()
plt.savefig(
    "visualizations/regression_feature_importance.png",
    dpi=300
)
plt.close()

# Decision Tree Regressor visualization
plt.figure(figsize=(20, 10))
plot_tree(
    regression_models["Decision Tree Regressor"],
    feature_names=regression_features,
    filled=True,
    rounded=True,
    fontsize=7
)
plt.title("Decision Tree Regressor")
plt.savefig(
    "visualizations/decision_tree_regressor.png",
    dpi=300
)
plt.close()

# Export regression tree using Graphviz
reg_dot_data = export_graphviz(
    regression_models["Decision Tree Regressor"],
    out_file=None,
    feature_names=regression_features,
    filled=True,
    rounded=True,
    special_characters=True
)

reg_graph = graphviz.Source(reg_dot_data)
reg_graph.render(
    "visualizations/decision_tree_regressor_graphviz",
    format="png",
    cleanup=True
)

# =====================================================
# FINAL SUMMARY
# =====================================================

print("\n========== FINAL SUMMARY ==========")

print("\nClassification Results:")
print(classification_df)

print("\nRegression Results:")
print(regression_df)

print("\nAll models trained and evaluated successfully!")
print("Check the output and visualizations folders.")