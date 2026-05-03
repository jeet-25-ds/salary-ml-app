from sklearn.metrics import r2_score, mean_squared_error
import numpy as np

def evaluate_model(name, y_test, y_pred):
    r2 = r2_score(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))

    print(f"{name} -> R2: {r2:.4f}, RMSE: {rmse:.2f}")

    return {"model": name, "r2": r2, "rmse": rmse}