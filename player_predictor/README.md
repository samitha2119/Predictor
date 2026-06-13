# FIFA 23 Player Performance Predictor

This project implements a complete machine learning pipeline in Python using `scikit-learn` to predict a football player's overall rating (1–99) based on their in-game stats, age, and financial attributes.

## Project Structure

```
player_predictor/
├── data/
│   └── players_fifa23.csv  # The FIFA 23 Player Dataset
├── notebooks/
│   └── eda.ipynb           # Jupyter Notebook containing Exploratory Data Analysis
├── model.py                # Preprocessing pipeline, model training & saving (serialization)
├── predict.py              # Loader script to make predictions on new input with confidence intervals
├── evaluate.py             # Evaluation script to print metrics and save plots
├── requirements.txt        # Python library dependencies
└── README.md               # Project documentation (this file)
```

## Setup & Installation

1. Make sure you have **Python 3** installed on your system.
2. Open your terminal, navigate to the `player_predictor` directory, and install the required packages:

   ```bash
   pip install -r requirements.txt
   ```

## Step-by-Step Execution

### 1. Exploratory Data Analysis (EDA)
To view the data distribution, null value check, and feature correlation heatmap, run the Jupyter Notebook:
- Run `jupyter notebook notebooks/eda.ipynb` or open it in your favorite notebook environment (e.g., VS Code).

### 2. Model Training
To preprocess the raw data, scale the attributes, train the models, and serialize the models and scalers, run:
```bash
python model.py
```
**Saved Artifacts:**
- `rf_model.pkl` (Random Forest Regressor, 200 estimators)
- `gb_model.pkl` (Gradient Boosting Regressor)
- `scaler.pkl` (StandardScaler fitted on the training set)

### 3. Evaluation and Visualization
To evaluate both models on the test set, print performance metrics (MAE, RMSE, and $R^2$), and output the analysis plots, run:
```bash
python evaluate.py
```
This script will print a comparative table to the console and save the following plots in the root directory:
- `actual_vs_predicted.png`: A scatter plot of actual vs. predicted values for both models compared to a perfect-fit diagonal reference line.
- `residuals_dist.png`: A histogram showing the distribution of residuals (prediction errors) with a KDE curve.
- `feature_importance.png`: A horizontal bar chart showing the top 10 most influential player attributes for rating prediction.
- `shap_summary.png`: A SHAP summary (beeswarm) plot demonstrating how feature values positively or negatively influence rating predictions.

### 4. Prediction Function
To run the prediction script with a sample player statistics dictionary and compute a 95% confidence interval, run:
```bash
python predict.py
```

---

## Machine Learning Decisions & Code Quality

### 1. Handling Column Naming Mismatches
The raw dataset mirror can contain CamelCase columns (e.g. `Overall`, `Age`, `ShortPassing`, `ValueEUR`), whereas some systems use snake_case (`overall`, `age`, `attacking_short_passing`, `value_eur`).
- **ML Decision**: We implement a case/alias mapping dictionary in `load_data()` in `model.py` to automatically rename and standardize columns to snake_case. This makes our code compatible with both the official Kaggle dataset schema and mirrored versions.

### 2. Data Leakage Prevention
Scaling features on the entire dataset prior to splitting introduces **data leakage** because the global mean and variance calculations would incorporate information from the test set.
- **ML Decision**: We split the dataset into an 80/20 train/test split *first*. We then fit our `StandardScaler` only on the training features (`X_train`) and apply the fitted scaler to transform both `X_train` and `X_test`. We serialize the fitted scaler to `scaler.pkl` for use at inference.

### 3. Ensemble Comparison
We train two distinct models to evaluate performance trade-offs:
- **Random Forest Regressor** (200 estimators): Highly robust to outliers, models complex non-linear interactions, and supports estimating prediction uncertainty.
- **Gradient Boosting Regressor**: Builds trees sequentially to minimize errors. Often achieves slightly higher accuracy, serving as a strong baseline for comparison.

### 4. Prediction Confidence Range
- **ML Decision**: Since a Random Forest consists of an ensemble of independent Decision Trees, we predict the target by computing the average of all trees. To estimate the prediction confidence range, we extract predictions from all 200 individual estimators. The standard deviation ($\sigma$) of these tree predictions indicates the model's agreement/uncertainty. A 95% confidence interval is computed as:
  $$\text{Confidence Interval} = [\mu - 1.96 \cdot \sigma, \mu + 1.96 \cdot \sigma]$$
  This gives the user a statistical representation of the prediction's reliability based on the player's specific attribute profile.

---

## Sample Performance Metrics
*Note: Results may vary slightly depending on library versions.*

| Model | MAE | RMSE | R² |
| :--- | :--- | :--- | :--- |
| **Random Forest** | 0.4468 | 0.6385 | 0.9912 |
| **Gradient Boosting** | 0.5401 | 0.7410 | 0.9881 |

## Sample Prediction Output
Input Statistics:
```python
{
    'age': 22, 'pace': 89, 'shooting': 91, 'passing': 75, 'dribbling': 80,
    'defending': 40, 'physic': 87, 'attacking_short_passing': 82, 
    'skill_ball_control': 82, 'movement_sprint_speed': 94, 
    'power_shot_power': 94, 'mentality_vision': 74,
    'value_eur': 120000000.0, 'wage_eur': 240000.0
}
```

Prediction Results:
- **Predicted Overall Rating**: 89.20
- **95% Confidence Interval**: [87.12, 91.28]
