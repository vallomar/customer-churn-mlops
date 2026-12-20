
import pandas as pd
import mlflow
import mlflow.sklearn

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)


# ==========================================
# 1. LOAD DATA
# ==========================================

df = pd.read_csv("data/raw/churn.csv")

X = df.drop(columns=["churn"])
y = df["churn"]

print("Dataset loaded:", df.shape)


# ==========================================
# 2. SPLIT DATA
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))


# ==========================================
# 3. MLFLOW CONFIGURATION
# ==========================================

mlflow.set_tracking_uri("sqlite:///mlflow.db")

mlflow.set_experiment("Customer-Churn-Prediction")


# ==========================================
# 4. DEFINE MODELS
# ==========================================

models = {

    "LogisticRegression": Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(max_iter=1000))
    ]),

    "RandomForest": Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", RandomForestClassifier(
            n_estimators=100,
            random_state=42
        ))
    ])

}


# ==========================================
# 5. TRAIN AND TRACK
# ==========================================

results = []

for model_name, model in models.items():

    print("\nTraining:", model_name)

    with mlflow.start_run(run_name=model_name):

        # Train
        model.fit(X_train, y_train)

        # Predict
        predictions = model.predict(X_test)

        # Metrics
        accuracy = accuracy_score(y_test, predictions)

        precision = precision_score(
            y_test, predictions, zero_division=0
        )

        recall = recall_score(
            y_test, predictions, zero_division=0
        )

        f1 = f1_score(
            y_test, predictions, zero_division=0
        )

        # Parameters
        mlflow.log_param("algorithm", model_name)
        mlflow.log_param("test_size", 0.2)
        mlflow.log_param("random_state", 42)

        if model_name == "LogisticRegression":

            mlflow.log_param("max_iter", 1000)

        elif model_name == "RandomForest":

            mlflow.log_param("n_estimators", 100)

        # Metrics
        mlflow.log_metric("accuracy", accuracy)
        mlflow.log_metric("precision", precision)
        mlflow.log_metric("recall", recall)
        mlflow.log_metric("f1_score", f1)

        # Model serialization
        model_log_kwargs = {}

        if model_name == "RandomForest":

            model_log_kwargs["skops_trusted_types"] = [
                "sklearn.tree._tree.Tree"
            ]

        mlflow.sklearn.log_model(
            sk_model=model,
            name="churn_model",
            **model_log_kwargs
        )

        # Save results
        results.append({
            "model": model_name,
            "accuracy": accuracy,
            "precision": precision,
            "recall": recall,
            "f1_score": f1
        })

        print("Accuracy:", accuracy)
        print("Precision:", precision)
        print("Recall:", recall)
        print("F1 Score:", f1)


# ==========================================
# 6. COMPARE RESULTS
# ==========================================

results_df = pd.DataFrame(results)

print("\n========== MODEL COMPARISON ==========")

print(
    results_df.sort_values(
        by="f1_score",
        ascending=False
    ).to_string(index=False)
)

print("\nAll experiments completed successfully!")
