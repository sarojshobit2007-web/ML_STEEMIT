import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import precision_score, recall_score, f1_score, average_precision_score
import joblib

def make_dataset():
    np.random.seed(42)
    n = 5000
    routes = ["Mumbai-Delhi", "Mumbai-Pune", "Delhi-Kolkata",
              "Chennai-Bangalore", "Mumbai-Ahmedabad"]
    seasons = np.random.choice(["Summer", "Winter", "Monsoon"], n)
    weather, temperature = [], []
    for season in seasons:
        if season == "Winter":
            weather.append(np.random.choice(["Clear", "Fog", "Rain"], p=[0.35, 0.55, 0.10]))
            temperature.append(np.random.randint(5, 22))
        elif season == "Monsoon":
            weather.append(np.random.choice(["Clear", "Rain", "Heavy Rain"], p=[0.20, 0.50, 0.30]))
            temperature.append(np.random.randint(20, 32))
        else:
            weather.append(np.random.choice(["Clear", "Rain", "Fog"], p=[0.80, 0.15, 0.05]))
            temperature.append(np.random.randint(25, 42))

    data = pd.DataFrame({
        "Train_ID": [f"TR{i}" for i in range(1001, 1001+n)],
        "Route": np.random.choice(routes, n),
        "Train_Type": np.random.choice(["Express", "Passenger", "Superfast"], n),
        "Season": seasons,
        "Weather": weather,
        "Congestion": np.random.choice(["Low", "Medium", "High"], n),
        "Temperature": temperature,
        "Previous_Delay": np.random.randint(0, 91, n),
        "Maintenance": np.random.choice(["Yes", "No"], n),
        "Distance_Remaining": np.random.randint(10, 800, n),
        "Scheduled_Hour": np.random.randint(0, 24, n)
    })
    delay = (
        data["Previous_Delay"] * 0.25
        + data["Weather"].map({"Clear": 0, "Rain": 6, "Fog": 12, "Heavy Rain": 15})
        + data["Congestion"].map({"Low": 0, "Medium": 5, "High": 10})
        + data["Maintenance"].map({"Yes": 8, "No": 0})
        + np.random.normal(0, 10, n)
    )
    data["Delay_Minutes"] = np.maximum(0, delay).round().astype(int)
    data["Delayed"] = (data["Delay_Minutes"] > 30).astype(int)
    data["Winter_Fog"] = ((data["Season"] == "Winter") & (data["Weather"] == "Fog")).astype(int)
    data["Previous_Delay_Category"] = data["Previous_Delay"].apply(
        lambda x: "Low" if x <= 10 else ("Medium" if x <= 30 else "High")
    )
    X = data.drop(columns=["Train_ID", "Delay_Minutes", "Delayed"])
    y = data["Delayed"]
    return data, X, y

def train_and_save():
    data, X, y = make_dataset()
    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=0.25, random_state=42, stratify=y_temp
    )

    numeric = X.select_dtypes(include=["int64", "float64"]).columns.tolist()
    categorical = X.select_dtypes(include=["object"]).columns.tolist()

    def make_preprocessor():
        return ColumnTransformer([
            ("num", StandardScaler(), numeric),
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical)
        ])

    models = {
        "Logistic Regression": Pipeline([
            ("preprocessor", make_preprocessor()),
            ("classifier", LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42))
        ]),
        "Random Forest": Pipeline([
            ("preprocessor", make_preprocessor()),
            ("classifier", RandomForestClassifier(n_estimators=200, max_depth=12,
                class_weight="balanced", random_state=42, n_jobs=-1))
        ])
    }

    try:
        from xgboost import XGBClassifier
        scale_weight = (y_train == 0).sum() / (y_train == 1).sum()
        models["XGBoost"] = Pipeline([
            ("preprocessor", make_preprocessor()),
            ("classifier", XGBClassifier(n_estimators=200, max_depth=5,
                learning_rate=0.05, scale_pos_weight=scale_weight,
                eval_metric="logloss", random_state=42, n_jobs=-1))
        ])
    except Exception:
        pass

    validation_rows = []
    for name, model in models.items():
        model.fit(X_train, y_train)
        pred = model.predict(X_val)
        prob = model.predict_proba(X_val)[:, 1]
        validation_rows.append({
            "Model": name,
            "Precision": precision_score(y_val, pred, zero_division=0),
            "Recall": recall_score(y_val, pred, zero_division=0),
            "F1 Score": f1_score(y_val, pred, zero_division=0),
            "PR-AUC": average_precision_score(y_val, prob)
        })

    comparison = pd.DataFrame(validation_rows).sort_values("PR-AUC", ascending=False)
    selected_name = comparison.iloc[0]["Model"]
    selected_model = models[selected_name]

    val_prob = selected_model.predict_proba(X_val)[:, 1]
    threshold_rows = []
    for threshold in np.arange(0.10, 0.91, 0.05):
        pred = (val_prob >= threshold).astype(int)
        threshold_rows.append({
            "Threshold": round(float(threshold), 2),
            "Precision": precision_score(y_val, pred, zero_division=0),
            "Recall": recall_score(y_val, pred, zero_division=0),
            "F1 Score": f1_score(y_val, pred, zero_division=0)
        })
    threshold_df = pd.DataFrame(threshold_rows)
    optimal_threshold = float(threshold_df.loc[threshold_df["F1 Score"].idxmax(), "Threshold"])

    test_prob = selected_model.predict_proba(X_test)[:, 1]
    test_pred = (test_prob >= optimal_threshold).astype(int)
    test_pr_auc = average_precision_score(y_test, test_prob)

    joblib.dump(selected_model, "final_train_delay_model.pkl")
    joblib.dump({
        "model_name": selected_name,
        "threshold": optimal_threshold,
        "test_pr_auc": float(test_pr_auc),
        "comparison": comparison.to_dict(orient="records"),
        "threshold_comparison": threshold_df.to_dict(orient="records"),
        "test_records": int(len(X_test)),
        "train_records": int(len(X_train)),
        "validation_records": int(len(X_val))
    }, "model_metadata.pkl")
    return selected_model, joblib.load("model_metadata.pkl"), data
