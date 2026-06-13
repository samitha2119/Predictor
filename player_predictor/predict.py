import os
import joblib
import numpy as np
import pandas as pd
from typing import Dict, Tuple, List

# Define the expected features in the exact training order
FEATURES: List[str] = [
    'age', 'pace', 'shooting', 'passing', 'dribbling', 'defending', 'physic',
    'attacking_short_passing', 'skill_ball_control', 'movement_sprint_speed',
    'power_shot_power', 'mentality_vision', 'value_eur', 'wage_eur'
]

def predict_player(
    player_stats: Dict[str, float], 
    model_path: str = "rf_model.pkl", 
    scaler_path: str = "scaler.pkl"
) -> Tuple[float, Tuple[float, float]]:
    """
    Predicts the overall rating of a player based on their stats and provides a 95% confidence range.

    Parameters:
    player_stats (Dict[str, float]): Dictionary containing the player's stats. 
                                     Must include all keys defined in FEATURES.
    model_path (str): Path to the saved RandomForestRegressor model.
    scaler_path (str): Path to the saved StandardScaler.

    Returns:
    Tuple[float, Tuple[float, float]]:
        - predicted_rating: The average predicted overall rating.
        - confidence_interval: A tuple of (lower_bound, upper_bound) for the 95% confidence range.
    """
    # 1. Validate inputs
    missing_features = [f for f in FEATURES if f not in player_stats]
    if missing_features:
        raise ValueError(f"Input player stats is missing required features: {missing_features}")
        
    # 2. Check if model and scaler exist
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model file not found at: {model_path}. Please run model.py first to train it.")
    if not os.path.exists(scaler_path):
        raise FileNotFoundError(f"Scaler file not found at: {scaler_path}. Please run model.py first.")
        
    # 3. Load model and scaler
    model = joblib.load(model_path)
    scaler = joblib.load(scaler_path)
    
    # 4. Prepare input data in the exact training order
    features_array = np.array([player_stats[f] for f in FEATURES]).reshape(1, -1)
    
    # Convert to DataFrame to keep feature names if the scaler was fit on a DataFrame
    features_df = pd.DataFrame(features_array, columns=FEATURES)
    
    # 5. Scale features using the trained scaler
    features_scaled = scaler.transform(features_df)
    
    # 6. Predict rating using the ensemble
    # ML Decision: The overall prediction is the mean of predictions from all individual decision trees.
    # To compute the confidence range, we query the predictions of each tree in the Random Forest.
    # The spread (standard deviation) of these tree predictions indicates the model's uncertainty.
    tree_predictions = np.array([estimator.predict(features_scaled)[0] for estimator in model.estimators_])
    
    predicted_rating = float(np.mean(tree_predictions))
    std_dev = float(np.std(tree_predictions))
    
    # Calculate a 95% confidence interval using 1.96 standard deviations
    # We clip the bounds to the realistic FIFA overall rating range of [1, 99]
    lower_bound = max(1.0, predicted_rating - 1.96 * std_dev)
    upper_bound = min(99.0, predicted_rating + 1.96 * std_dev)
    
    return predicted_rating, (lower_bound, upper_bound)

if __name__ == "__main__":
    # Sample player profile (e.g., a high-performing striker like Erling Haaland / Robert Lewandowski type)
    sample_player = {
        'age': 22,
        'pace': 89,
        'shooting': 91,
        'passing': 75,
        'dribbling': 80,
        'defending': 40,
        'physic': 87,
        'attacking_short_passing': 82,
        'skill_ball_control': 82,
        'movement_sprint_speed': 94,
        'power_shot_power': 94,
        'mentality_vision': 74,
        'value_eur': 120000000.0, # 120M EUR
        'wage_eur': 240000.0        # 240k EUR
    }
    
    print("Running predict_player() with sample stats:")
    for k, v in sample_player.items():
        print(f"  {k}: {v}")
        
    try:
        pred_rating, (ci_lower, ci_upper) = predict_player(
            player_stats=sample_player,
            model_path="rf_model.pkl",
            scaler_path="scaler.pkl"
        )
        print("\nPrediction Results:")
        print(f"  Predicted Overall Rating: {pred_rating:.2f}")
        print(f"  95% Confidence Interval:  [{ci_lower:.2f}, {ci_upper:.2f}]")
    except Exception as e:
        print(f"\nError: {e}")
        print("Note: If the error is 'Model file not found', please execute model.py first to train the model.")
