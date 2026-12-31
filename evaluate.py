import pandas as pd
import numpy as np

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    mean_absolute_percentage_error
)

df = pd.read_csv("data/model_dataset.csv")

df["date"] = pd.to_datetime(df["date"])
df = df.sort_values(["commodity", "date"])

results = []

for commodity in ["Potato", "Onion", "Tomato"]:

    data = df[df["commodity"] == commodity].copy()

    data["lag_1"] = data["price"].shift(1)
    data["lag_2"] = data["price"].shift(2)
    data["lag_3"] = data["price"].shift(3)
    data["lag_7"] = data["price"].shift(7)

    data = data.dropna()

    split = int(len(data) * 0.8)

    train = data.iloc[:split]
    test = data.iloc[split:]

    features = ["lag_1", "lag_2", "lag_3", "lag_7"]

    X_train = train[features]
    y_train = train["price"]

    X_test = test[features]
    y_test = test["price"]

    baseline_pred = test["lag_1"]

    model = RandomForestRegressor(
        n_estimators=200,
        random_state=42
    )

    model.fit(X_train, y_train)
    model_pred = model.predict(X_test)

    for name, pred in [
        ("Previous-price baseline", baseline_pred),
        ("Price-only regression", model_pred)
    ]:

        mae = mean_absolute_error(y_test, pred)

        rmse = np.sqrt(
            mean_squared_error(y_test, pred)
        )

        mape = (
            mean_absolute_percentage_error(
                y_test, pred
            ) * 100
        )

        results.append({
            "Commodity": commodity,
            "Model": name,
            "MAE": round(mae, 2),
            "RMSE": round(rmse, 2),
            "MAPE (%)": round(mape, 2)
        })

results_df = pd.DataFrame(results)

print("\nMODEL PERFORMANCE RESULTS\n")
print(results_df.to_string(index=False))

results_df.to_csv(
    "data/model_results.csv",
    index=False
)

print("\nResults saved to data/model_results.csv")