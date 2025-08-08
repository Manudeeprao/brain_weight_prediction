# brain_weight_prediction.py
"""
Brain Weight Prediction using Regression Models
Author: Jupally Manudeep Rao
Description: Predicts human brain weight from head size data using multiple regression models.
Dataset: https://www.kaggle.com/anubhabswain/brain-weight-in-humans
"""

import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, Lasso, Ridge
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.svm import SVR
from sklearn.neural_network import MLPRegressor
from xgboost import XGBRegressor
from sklearn.preprocessing import StandardScaler

# -----------------------------
# 1. Load Dataset
# -----------------------------
dataset = pd.read_csv('dataset.csv')  # Use relative path

X = dataset.iloc[:, 2].values.reshape(-1, 1)  # Head Size
y = dataset['Brain Weight(grams)']

# -----------------------------
# 2. Train-Test Split
# -----------------------------
x_train, x_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)

# -----------------------------
# 3. Feature Scaling (for SVR, MLP)
# -----------------------------
scaler = StandardScaler()
x_train_scaled = scaler.fit_transform(x_train)
x_test_scaled = scaler.transform(x_test)

# -----------------------------
# Helper Function for Plotting
# -----------------------------
def plot_results(x, y_true, y_pred, title):
    plt.figure(figsize=[10, 5])
    plt.scatter(x, y_true, color='blue', label='Actual')
    plt.plot(x, y_pred, color='green', label='Predicted')
    plt.title(title, color='red')
    plt.xlabel("Head Size (cm³)", color='red')
    plt.ylabel("Brain Weight (grams)", color='red')
    plt.legend()
    plt.show()

# -----------------------------
# 4. Models to Train
# -----------------------------
models = {
    "Linear Regression": LinearRegression(),
    "Decision Tree": DecisionTreeRegressor(),
    "Random Forest": RandomForestRegressor(),
    "Lasso Regression": Lasso(alpha=0.1),
    "Ridge Regression": Ridge(alpha=0.1),
    "XGBoost Regression": XGBRegressor(),
    "MLP Regression": MLPRegressor(max_iter=1000),
    "Gradient Boosting": GradientBoostingRegressor(),
    "SVR": SVR()
}

results = {}

# -----------------------------
# 5. Train & Evaluate Models
# -----------------------------
for name, model in models.items():
    # Use scaled data for SVR & MLP
    if name in ["SVR", "MLP Regression"]:
        model.fit(x_train_scaled, y_train)
        y_pred = model.predict(x_test_scaled)
        score = model.score(x_test_scaled, y_test)
        plot_results(x_test_scaled, y_test, y_pred, f"{name} on Head Size vs Brain Weight")
    else:
        model.fit(x_train, y_train)
        y_pred = model.predict(x_test)
        score = model.score(x_test, y_test)
        plot_results(x_test, y_test, y_pred, f"{name} on Head Size vs Brain Weight")

    results[name] = round(score, 4)

# -----------------------------
# 6. Show Summary Table
# -----------------------------
print("\nModel Performance (R² Scores):")
df_results = pd.DataFrame(list(results.items()), columns=["Model", "R² Score"])
print(df_results.sort_values(by="R² Score", ascending=False))
