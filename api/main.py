import mlflow
import pandas as pd

from fastapi import FastAPI
from pydantic import BaseModel

app = FastAPI(title="Customer Churn API")

mlflow.set_tracking_uri("sqlite:///mlflow.db")

model = mlflow.pyfunc.load_model(
    "models:/CustomerChurnModel@champion"
)

class Customer(BaseModel):
    age: int
    tenure: int
    monthly_charges: float
    support_calls: int
    contract_months: int

@app.get("/")
def home():
    return {"message": "Customer Churn API is running"}

@app.post("/predict")
def predict(customer: Customer):
    data = pd.DataFrame([customer.model_dump()])
    prediction = model.predict(data)[0]

    return {
        "churn_prediction": int(prediction),
        "result": "Will leave" if prediction == 1 else "Will stay"
    }