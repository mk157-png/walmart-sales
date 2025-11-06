import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from xgboost import XGBRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

# Load dataset
df = pd.read_csv("C:/Users/marya/OneDrive/Attachments/Desktop/machine learning/Walmart.csv")

# Clean column names
df.columns = df.columns.str.strip().str.replace(" ", "_").str.lower()

# Convert date column to datetime
df["date"] = pd.to_datetime(df["date"], errors="coerce")

# Drop rows with invalid dates
df.dropna(subset=["date"], inplace=True)

# Sort by date
df = df.sort_values("date")

# Create time-based features
df["day"] = df["date"].dt.day
df["month"] = df["date"].dt.month
df["year"] = df["date"].dt.year
df["weekofyear"] = df["date"].dt.isocalendar().week.astype(int)

# Lag and rolling features
df["lag_1"] = df["weekly_sales"].shift(1)
df["rolling_mean_4"] = df["weekly_sales"].shift(1).rolling(window=4).mean()

# Drop rows with NaNs from lag/rolling
df.dropna(inplace=True)

# Dynamically select available features
expected_features = ["store", "dept", "day", "month", "year", "weekofyear", "lag_1", "rolling_mean_4"]
features = [col for col in expected_features if col in df.columns]

# Features and target
X = df[features]
y = df["weekly_sales"]

# Time-aware train-test split (last 20% as test)
split_index = int(len(df) * 0.8)
X_train, X_test = X.iloc[:split_index], X.iloc[split_index:]
y_train, y_test = y.iloc[:split_index], y.iloc[split_index:]

# Train XGBoost regressor
model = XGBRegressor(n_estimators=100, learning_rate=0.1, max_depth=5, random_state=42)
model.fit(X_train, y_train)

# Predict
y_pred = model.predict(X_test)

# Evaluation
print("\nModel Evaluation:")
print("RMSE:", np.sqrt(mean_squared_error(y_test, y_pred)))
print("MAE:", mean_absolute_error(y_test, y_pred))
print("R² Score:", r2_score(y_test, y_pred))

# Plot actual vs predicted
plt.figure(figsize=(12, 6))
plt.plot(df["date"].iloc[split_index:], y_test.values, label="Actual", color="blue")
plt.plot(df["date"].iloc[split_index:], y_pred, label="Predicted", color="orange")
plt.title("Walmart Sales Forecast: Actual vs Predicted")
plt.xlabel("Date")
plt.ylabel("Weekly Sales")
plt.legend()
plt.tight_layout()
plt.show()
