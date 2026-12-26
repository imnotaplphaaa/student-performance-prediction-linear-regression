"""Workora Task 2: supervised learning with Linear Regression."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score

HERE = Path(__file__).resolve().parent
OUT = HERE / "outputs"
OUT.mkdir(exist_ok=True)

df = pd.read_csv(HERE / "ml_student_scores_v1.csv")
features = ["study_hours_per_week", "attendance_pct", "practice_tests_taken"]
X, y = df[features], df["final_score"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42
)
model = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("regressor", LinearRegression())
])
model.fit(X_train, y_train)
predictions = model.predict(X_test)

mae = mean_absolute_error(y_test, predictions)
r2 = r2_score(y_test, predictions)
print("Dataset shape:", df.shape)
print("Training rows:", len(X_train), "| Test rows:", len(X_test))
print("Missing values before imputation:\\n", df[features].isna().sum())
print(f"Test MAE: {mae:.2f} marks")
print(f"Test R2: {r2:.3f}")

plt.figure(figsize=(8, 5))
plt.scatter(y_test, predictions, alpha=0.7, label="Test records")
low = min(y_test.min(), predictions.min()) - 2
high = max(y_test.max(), predictions.max()) + 2
plt.plot([low, high], [low, high], "--", label="Perfect prediction")
plt.xlabel("Actual final score")
plt.ylabel("Predicted final score")
plt.title("Actual vs Predicted Final Scores")
plt.legend()
plt.tight_layout()
plt.savefig(OUT / "actual_vs_predicted.png", dpi=160)
plt.close()

results = X_test.copy()
results["actual_score"] = y_test
results["predicted_score"] = predictions
results["absolute_error"] = np.abs(results["actual_score"] - results["predicted_score"])
largest = results.sort_values("absolute_error", ascending=False).iloc[0]
print("\\nLargest error record:\\n", largest)
