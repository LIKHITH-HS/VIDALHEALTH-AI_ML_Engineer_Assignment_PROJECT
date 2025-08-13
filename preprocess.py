# preprocess.py
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import joblib
import os

DATA_PATH = "data/customer_claim_data.csv"
SCALER_PATH = "scaler.pkl"

def prepare_data(test_size=0.2, random_state=42):
    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(
            f"Data file not found at '{DATA_PATH}'. Please place your CSV at this path: {DATA_PATH}"
        )
    df = pd.read_csv(DATA_PATH)
    X = df[['age','annual_income','health_score','number_of_dependents','is_smoker']].values
    y = df['is_claim'].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=random_state
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    joblib.dump(scaler, SCALER_PATH)
    print(f"Saved scaler -> {SCALER_PATH}")
    return X_train_scaled, X_test_scaled, y_train, y_test

if __name__ == "__main__":
    prepare_data()
