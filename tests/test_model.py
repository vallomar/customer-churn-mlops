import mlflow
import pandas as pd

def test_model_prediction():
    mlflow.set_tracking_uri("sqlite:///mlflow.db")

    model = mlflow.pyfunc.load_model(
        "models:/CustomerChurnModel@champion"
    )

    customer = pd.DataFrame([{
        "age": 35,
        "tenure": 12,
        "monthly_charges": 100.0,
        "support_calls": 5,
        "contract_months": 1
    }])

    prediction = model.predict(customer)

    assert len(prediction) == 1
    assert prediction[0] in [0, 1]