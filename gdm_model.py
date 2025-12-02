
import joblib
import pandas as pd
import numpy as np

# ===== Load trained model package =====

# gdm_xgb_model_package.pkl must be in the same folder as this script
package = joblib.load("gdm_xgb_model_package.pkl")

xgb_model = package["model"]
feature_cols_combined = package["features"]
global_medians = package["medians"]

def predict_gdm_for_patient(patient_data: dict, threshold: float = 0.5):
    """
    Predict GDM risk for a single patient.

    Parameters
    ----------
    patient_data : dict
        Dictionary with feature values, keys must match feature_cols_combined.
    threshold : float, optional
        Decision threshold for class prediction (default 0.5).

    Returns
    -------
    prob : float
        Predicted probability of GDM.
    pred : int
        Predicted class (0 = no GDM, 1 = GDM).
    """

    # Build DataFrame with one row and correct column order
    X_new = pd.DataFrame([patient_data], columns=feature_cols_combined)

    # Replace infinities and fill missing values with medians
    X_new = X_new.replace([np.inf, -np.inf], np.nan)
    X_new = X_new.fillna(global_medians)

    # Predict probability
    prob = xgb_model.predict_proba(X_new)[:, 1][0]
    pred = int(prob >= threshold)

    return prob, pred

if __name__ == "__main__":
    # Example usage
    example_patient = {key: 0 for key in feature_cols_combined}
    # TODO: fill example_patient with real values

    prob, pred = predict_gdm_for_patient(example_patient)
    print("Predicted GDM probability:", prob)
    print("Predicted class (0=no GDM, 1=GDM):", pred)
