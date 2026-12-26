# Workora – AI & Machine Learning – Task 2
## Supervised Learning: Linear Regression

### Project files
- `Workora_Task_2_Linear_Regression.ipynb` – completed Google Colab/Jupyter notebook.
- `ml_student_scores_v1.csv` – supplied synthetic dataset.
- `train_linear_regression.py` – standalone runnable Python script.
- `outputs/actual_vs_predicted.png` – generated evaluation plot.

### What the project does
1. Loads the student scores CSV with pandas.
2. Uses study hours per week, attendance percentage, and practice tests taken as input features.
3. Splits the data into 80% training and 20% testing with `random_state=42`.
4. Handles missing predictor values with median imputation fitted only on the training data.
5. Trains a scikit-learn LinearRegression model.
6. Reports Mean Absolute Error (MAE) and R-squared (R²).
7. Plots predicted scores against actual scores and identifies the largest test-set error.
8. Explains limitations and unsuitable uses of the model.

### Results from this dataset and fixed split
- Dataset shape: 400 rows × 7 columns
- Training records: 320
- Test records: 80
- Test MAE: 6.59 marks
- Test R²: 0.495
- Largest absolute test error: 31.40 marks (actual score 11, predicted score 42.40)

### Run in Google Colab
1. Download the notebook and CSV.
2. Open https://colab.research.google.com/ and upload the `.ipynb` notebook.
3. Upload `ml_student_scores_v1.csv` using the Files panel on the left.
4. Select **Runtime → Run all**.

### Run locally
Install dependencies:
```bash
pip install pandas numpy matplotlib scikit-learn
```
Keep the CSV and Python script in the same folder and run:
```bash
python train_linear_regression.py
```

### Important limitations
This model is for learning only. It must not be used for high-stakes decisions about students. The data is synthetic, only three predictors are used, and prediction errors remain. The model shows patterns in this dataset, not causation or guaranteed real-world performance.
