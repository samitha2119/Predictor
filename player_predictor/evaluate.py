import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import shap
from typing import List

# Import our helper functions from model.py to ensure identical data pipeline
from model import load_data, preprocess_data, FEATURES, TARGET

def evaluate_models(
    rf_model, 
    gb_model, 
    X_test_scaled: np.ndarray, 
    y_test: np.ndarray
) -> pd.DataFrame:
    """
    Calculates and prints MAE, RMSE, and R2 for both Random Forest and Gradient Boosting models.

    Parameters:
    rf_model: Trained Random Forest model.
    gb_model: Trained Gradient Boosting model.
    X_test_scaled (np.ndarray): Scaled test features.
    y_test (np.ndarray): True target values.

    Returns:
    pd.DataFrame: A DataFrame comparing the metrics of both models.
    """
    # 1. Predictions
    rf_preds = rf_model.predict(X_test_scaled)
    gb_preds = gb_model.predict(X_test_scaled)
    
    # 2. Calculate metrics
    metrics = {
        "Random Forest": {
            "MAE": mean_absolute_error(y_test, rf_preds),
            "RMSE": np.sqrt(mean_squared_error(y_test, rf_preds)),
            "R2": r2_score(y_test, rf_preds)
        },
        "Gradient Boosting": {
            "MAE": mean_absolute_error(y_test, gb_preds),
            "RMSE": np.sqrt(mean_squared_error(y_test, gb_preds)),
            "R2": r2_score(y_test, gb_preds)
        }
    }
    
    df_metrics = pd.DataFrame(metrics).T
    
    print("\n================== MODEL PERFORMANCE COMPARISON ==================")
    print(df_metrics.to_string(formatters={
        'MAE': '{:,.4f}'.format,
        'RMSE': '{:,.4f}'.format,
        'R2': '{:,.4f}'.format
    }))
    print("==================================================================")
    
    # Explain ML Decision:
    # We compare MAE (average absolute error) and RMSE (penalizes larger errors more heavily).
    # R2 represents the proportion of variance explained by the features (closer to 1.0 is better).
    
    return df_metrics

def plot_actual_vs_predicted(
    y_test: np.ndarray, 
    rf_preds: np.ndarray, 
    gb_preds: np.ndarray, 
    output_dir: str = "."
) -> None:
    """
    Plots Actual vs Predicted scatter chart with a perfect-fit reference line for both models.

    Parameters:
    y_test (np.ndarray): True target values.
    rf_preds (np.ndarray): Random Forest predictions.
    gb_preds (np.ndarray): Gradient Boosting predictions.
    output_dir (str): Directory where to save the plot.
    """
    plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
    fig, axes = plt.subplots(1, 2, figsize=(16, 7), sharey=True)
    
    # Colors and aesthetics: Deep slate blue for scatter points, vibrant crimson for perfect fit
    scatter_color = "#3f51b5"
    ref_line_color = "#e91e63"
    
    # Random Forest Plot
    axes[0].scatter(y_test, rf_preds, alpha=0.4, color=scatter_color, edgecolors='none', s=15)
    axes[0].plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 
                 color=ref_line_color, linestyle='--', linewidth=2, label='Perfect Fit')
    axes[0].set_title("Random Forest: Actual vs Predicted Overall", fontsize=13, fontweight='bold', pad=10)
    axes[0].set_xlabel("Actual Overall Rating", fontsize=11)
    axes[0].set_ylabel("Predicted Overall Rating", fontsize=11)
    axes[0].legend(loc='upper left')
    
    # Gradient Boosting Plot
    axes[1].scatter(y_test, gb_preds, alpha=0.4, color="#009688", edgecolors='none', s=15)
    axes[1].plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 
                 color=ref_line_color, linestyle='--', linewidth=2, label='Perfect Fit')
    axes[1].set_title("Gradient Boosting: Actual vs Predicted Overall", fontsize=13, fontweight='bold', pad=10)
    axes[1].set_xlabel("Actual Overall Rating", fontsize=11)
    axes[1].legend(loc='upper left')
    
    plt.suptitle("Model Evaluation: Actual vs Predicted Ratings", fontsize=16, fontweight='bold', y=0.98)
    plt.tight_layout()
    
    plot_path = os.path.join(output_dir, "actual_vs_predicted.png")
    plt.savefig(plot_path, dpi=300)
    plt.close()
    print(f"Saved scatter chart -> {plot_path}")

def plot_residuals_distribution(
    y_test: np.ndarray, 
    rf_preds: np.ndarray, 
    gb_preds: np.ndarray, 
    output_dir: str = "."
) -> None:
    """
    Plots the distribution of prediction residuals (errors) for both models.

    Parameters:
    y_test (np.ndarray): True target values.
    rf_preds (np.ndarray): Random Forest predictions.
    gb_preds (np.ndarray): Gradient Boosting predictions.
    output_dir (str): Directory where to save the plot.
    """
    rf_residuals = y_test - rf_preds
    gb_residuals = y_test - gb_preds
    
    plt.figure(figsize=(12, 6))
    
    # Kernel Density Estimate (KDE) and Histogram for residuals
    # Residuals should ideally be normally distributed around 0
    sns.histplot(rf_residuals, kde=True, label=f"Random Forest (Mean Err: {rf_residuals.mean():.4f})", 
                 color="#3f51b5", alpha=0.4, bins=40)
    sns.histplot(gb_residuals, kde=True, label=f"Gradient Boosting (Mean Err: {gb_residuals.mean():.4f})", 
                 color="#009688", alpha=0.4, bins=40)
    
    plt.axvline(0, color='red', linestyle='--', linewidth=1.5, label='Zero Error')
    plt.title("Distribution of Residuals (Actual - Predicted)", fontsize=14, fontweight='bold', pad=15)
    plt.xlabel("Residual Error", fontsize=12)
    plt.ylabel("Density / Count", fontsize=12)
    plt.legend(fontsize=10)
    plt.tight_layout()
    
    plot_path = os.path.join(output_dir, "residuals_dist.png")
    plt.savefig(plot_path, dpi=300)
    plt.close()
    print(f"Saved residuals distribution -> {plot_path}")

def plot_feature_importance(
    rf_model, 
    features_list: List[str], 
    output_dir: str = "."
) -> None:
    """
    Plots the top 10 feature importances from the Random Forest model as a horizontal bar chart.

    Parameters:
    rf_model: Trained Random Forest Regressor.
    features_list (List[str]): List of the input feature names.
    output_dir (str): Directory where to save the plot.
    """
    importances = rf_model.feature_importances_
    indices = np.argsort(importances)[::-1]
    
    # Create DataFrame for plotting
    df_imp = pd.DataFrame({
        'Feature': [features_list[i] for i in indices],
        'Importance': [importances[i] for i in indices]
    })
    
    # Filter to top 10
    df_imp_top10 = df_imp.head(10).copy()
    # Reverse order so that the highest importance is at the top in a horizontal chart
    df_imp_top10 = df_imp_top10.iloc[::-1]
    
    plt.figure(figsize=(10, 6))
    
    # Visual aesthetics: Harmonious gradient palette
    colors = sns.color_palette("viridis", len(df_imp_top10))
    bars = plt.barh(df_imp_top10['Feature'], df_imp_top10['Importance'], color=colors, edgecolor='none', height=0.6)
    
    # Add numerical labels inside/beside the bars
    for bar in bars:
        width = bar.get_width()
        plt.text(width + 0.005, bar.get_y() + bar.get_height()/2, f"{width:.3f}", 
                 va='center', ha='left', fontsize=10, fontweight='bold', color='#333333')
                 
    plt.title("Top 10 Feature Importances (Random Forest)", fontsize=14, fontweight='bold', pad=15)
    plt.xlabel("Gini Importance Score", fontsize=12)
    plt.ylabel("Player Attribute", fontsize=12)
    plt.xlim(0, max(df_imp_top10['Importance']) * 1.15) # Give space for text labels
    plt.grid(axis='x', linestyle=':', alpha=0.6)
    plt.tight_layout()
    
    plot_path = os.path.join(output_dir, "feature_importance.png")
    plt.savefig(plot_path, dpi=300)
    plt.close()
    print(f"Saved feature importance chart -> {plot_path}")

def generate_shap_summary(
    rf_model, 
    X_test_scaled: np.ndarray, 
    features_list: List[str], 
    output_dir: str = "."
) -> None:
    """
    Generates and saves a SHAP summary plot using a representative subset of the test data.

    Parameters:
    rf_model: Trained Random Forest model.
    X_test_scaled (np.ndarray): Scaled test features.
    features_list (List[str]): List of the input feature names.
    output_dir (str): Directory where to save the plot.
    """
    print("Calculating SHAP values for Random Forest model on 200 sample test subset...")
    
    # ML Decision:
    # SHAP TreeExplainer is highly efficient for Random Forest models.
    # To reduce memory usage and speed up execution, we explain a representative sample of 200 players.
    explainer = shap.TreeExplainer(rf_model)
    X_sample = X_test_scaled[:200]
    shap_values = explainer(X_sample)
    
    plt.figure(figsize=(10, 6))
    
    # Plot beeswarm summary
    # Passing feature_names allows matching the scaled array back to original attributes
    shap.summary_plot(shap_values, X_sample, feature_names=features_list, show=False)
    
    plt.title("SHAP Summary beeswarm Plot (Random Forest)", fontsize=14, fontweight='bold', pad=15)
    plt.tight_layout()
    
    plot_path = os.path.join(output_dir, "shap_summary.png")
    plt.savefig(plot_path, dpi=300)
    plt.close()
    print(f"Saved SHAP summary plot -> {plot_path}")

def main() -> None:
    """
    Main execution function for model evaluation and visualization.
    """
    data_path = os.path.join("data", "players_fifa23.csv")
    
    # Check if models exist
    if not (os.path.exists("rf_model.pkl") and os.path.exists("gb_model.pkl") and os.path.exists("scaler.pkl")):
        print("Required artifacts (models/scaler) not found. Running model training first...")
        # If model artifacts are missing, run training automatically
        import model
        model.main()
        
    # Load models and scaler
    print("Loading models and scaler...")
    rf_model = joblib.load("rf_model.pkl")
    gb_model = joblib.load("gb_model.pkl")
    scaler = joblib.load("scaler.pkl")
    
    # Load and preprocess data to get the exact test split (20% of data)
    print("Loading and preprocessing evaluation data...")
    df = load_data(data_path)
    X_train_scaled, X_test_scaled, y_train, y_test, _ = preprocess_data(df)
    
    # Predict for evaluations
    rf_preds = rf_model.predict(X_test_scaled)
    gb_preds = gb_model.predict(X_test_scaled)
    
    # 1. Print MAE, RMSE, and R2 comparison
    evaluate_models(rf_model, gb_model, X_test_scaled, y_test)
    
    # 2. Plot Actual vs Predicted
    plot_actual_vs_predicted(y_test, rf_preds, gb_preds)
    
    # 3. Plot Residuals Distribution
    plot_residuals_distribution(y_test, rf_preds, gb_preds)
    
    # 4. Feature importance chart
    plot_feature_importance(rf_model, FEATURES)
    
    # 5. SHAP summary plot
    generate_shap_summary(rf_model, X_test_scaled, FEATURES)
    
    print("\nAll model evaluations and visualizations have been successfully generated!")

if __name__ == "__main__":
    main()
