import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
import joblib
from typing import Tuple, List

# Define the standard list of features and target as requested
TARGET: str = 'overall'
FEATURES: List[str] = [
    'age', 'pace', 'shooting', 'passing', 'dribbling', 'defending', 'physic',
    'attacking_short_passing', 'skill_ball_control', 'movement_sprint_speed',
    'power_shot_power', 'mentality_vision', 'value_eur', 'wage_eur'
]

# Column mapping for handling CamelCase naming conventions in some dataset mirrors
COLUMN_MAPPING = {
    'Overall': 'overall',
    'Age': 'age',
    'PaceTotal': 'pace',
    'ShootingTotal': 'shooting',
    'PassingTotal': 'passing',
    'DribblingTotal': 'dribbling',
    'DefendingTotal': 'defending',
    'PhysicalityTotal': 'physic',
    'ShortPassing': 'attacking_short_passing',
    'BallControl': 'skill_ball_control',
    'SprintSpeed': 'movement_sprint_speed',
    'ShotPower': 'power_shot_power',
    'Vision': 'mentality_vision',
    'ValueEUR': 'value_eur',
    'WageEUR': 'wage_eur'
}

def load_data(file_path: str) -> pd.DataFrame:
    """
    Loads the CSV player dataset and checks for expected columns.
    Maps CamelCase columns to standard lowercase names if needed.

    Parameters:
    file_path (str): The path to the CSV file.

    Returns:
    pd.DataFrame: Loaded and renamed DataFrame.
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Dataset not found at: {file_path}")
        
    df = pd.read_csv(file_path)
    print(f"Initial raw dataset shape: {df.shape}")
    
    # Check for CamelCase column names and rename them for consistency with Kaggle spec
    rename_dict = {col: COLUMN_MAPPING[col] for col in df.columns if col in COLUMN_MAPPING}
    if rename_dict:
        print(f"Renaming {len(rename_dict)} columns from CamelCase to snake_case features...")
        df = df.rename(columns=rename_dict)
        
    # Verify that target and features exist in dataset
    missing_features = [f for f in [TARGET] + FEATURES if f not in df.columns]
    if missing_features:
        raise KeyError(f"The following required columns were missing from the dataset: {missing_features}")
        
    return df

def preprocess_data(df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, StandardScaler]:
    """
    Cleans, preprocesses, scales, and splits the data.
    
    - Converts value_eur and wage_eur to numeric.
    - Drops rows with missing values in selected features.
    - Fits StandardScaler on train set and scales both train and test.
    - Splits into 80% train, 20% test (random_state=42).

    Parameters:
    df (pd.DataFrame): The input raw DataFrame.

    Returns:
    Tuple: X_train_scaled, X_test_scaled, y_train, y_test, fitted_scaler
    """
    # 1. Convert value_eur and wage_eur to numeric, converting non-numeric strings to NaN
    # This handles any currency symbols or formatting issues that might be present
    df['value_eur'] = pd.to_numeric(df['value_eur'], errors='coerce')
    df['wage_eur'] = pd.to_numeric(df['wage_eur'], errors='coerce')
    
    # 2. Keep only our target and input features for training
    data_subset = df[[TARGET] + FEATURES].copy()
    
    # 3. Drop rows with missing values in target or selected features
    initial_rows = len(data_subset)
    data_subset = data_subset.dropna()
    dropped_rows = initial_rows - len(data_subset)
    print(f"Dropped {dropped_rows} rows containing missing values. Remaining rows: {len(data_subset)}")
    
    # Separate features and target
    X = data_subset[FEATURES]
    y = data_subset[TARGET].values
    
    # 4. Split data: 80% train, 20% test
    # random_state is set to 42 for reproducibility
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    print(f"Train set size: {X_train.shape[0]}, Test set size: {X_test.shape[0]}")
    
    # 5. Scale features using StandardScaler
    # ML Decision: Fit the scaler ONLY on X_train and use it to transform both X_train and X_test.
    # This prevents 'data leakage' from the test set into the training set.
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    return X_train_scaled, X_test_scaled, y_train, y_test, scaler

def train_models(X_train: np.ndarray, y_train: np.ndarray) -> Tuple[RandomForestRegressor, GradientBoostingRegressor]:
    """
    Trains RandomForestRegressor and GradientBoostingRegressor models.

    Parameters:
    X_train (np.ndarray): Scaled training features.
    y_train (np.ndarray): Training target values.

    Returns:
    Tuple: trained RandomForestRegressor, trained GradientBoostingRegressor
    """
    print("\n--- Training RandomForestRegressor ---")
    # RandomForestRegressor: n_estimators=200, random_state=42 for reproducibility.
    # Random Forest is highly robust to outliers and can model complex non-linear relationships.
    rf_model = RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1)
    rf_model.fit(X_train, y_train)
    print("Random Forest Regressor training completed.")
    
    print("\n--- Training GradientBoostingRegressor ---")
    # GradientBoostingRegressor: trains sequentially, correcting errors of previous trees.
    # Often achieves higher accuracy than Random Forest, though it takes longer to train.
    gb_model = GradientBoostingRegressor(random_state=42)
    gb_model.fit(X_train, y_train)
    print("Gradient Boosting Regressor training completed.")
    
    return rf_model, gb_model

def save_artifacts(rf_model: RandomForestRegressor, gb_model: GradientBoostingRegressor, scaler: StandardScaler, output_dir: str = ".") -> None:
    """
    Saves trained models and the fitted scaler using joblib.

    Parameters:
    rf_model (RandomForestRegressor): Trained Random Forest model.
    gb_model (GradientBoostingRegressor): Trained Gradient Boosting model.
    scaler (StandardScaler): Fitted feature scaler.
    output_dir (str): Directory where to save the files.
    """
    os.makedirs(output_dir, exist_ok=True)
    
    rf_path = os.path.join(output_dir, "rf_model.pkl")
    gb_path = os.path.join(output_dir, "gb_model.pkl")
    scaler_path = os.path.join(output_dir, "scaler.pkl")
    
    joblib.dump(rf_model, rf_path)
    joblib.dump(gb_model, gb_path)
    joblib.dump(scaler, scaler_path)
    
    print(f"\nSuccessfully saved artifacts:")
    print(f"- Random Forest model -> {rf_path}")
    print(f"- Gradient Boosting model -> {gb_path}")
    print(f"- Scaler -> {scaler_path}")

def main() -> None:
    """
    Main execution function for model training.
    """
    data_path = os.path.join("data", "players_fifa23.csv")
    
    # Load
    df = load_data(data_path)
    
    # Preprocess
    X_train, X_test, y_train, y_test, scaler = preprocess_data(df)
    
    # Train
    rf_model, gb_model = train_models(X_train, y_train)
    
    # Save
    save_artifacts(rf_model, gb_model, scaler)

if __name__ == "__main__":
    main()
