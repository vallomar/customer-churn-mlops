import mlflow
import pandas as pd

mlflow.set_tracking_uri("sqlite:///mlflow.db")

# Load the registered champion model
model = mlflow.pyfunc.load_model(
    "models:/CustomerChurnModel@champion"
)

# New customer
customer = pd.DataFrame([{
    "age": 35,
    "tenure": 12,
    "monthly_charges": 100.0,
    "support_calls": 5,
    "contract_months": 1
}])

# Prediction
prediction = model.predict(customer)

print("Customer churn prediction:", prediction[0])