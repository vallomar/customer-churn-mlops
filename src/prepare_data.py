
import numpy as np
import pandas as pd
from pathlib import Path

# 1. Reproducibility: نفس البيانات في كل تشغيل
np.random.seed(42)

# 2. Generate customer information
n = 1000

age = np.random.randint(18, 75, n)
tenure = np.random.randint(1, 72, n)
monthly_charges = np.random.uniform(20, 150, n)
support_calls = np.random.randint(0, 10, n)
contract_months = np.random.choice([1, 12, 24], n)

# 3. Generate probability of customer churn
score = (
    -2.0
    - 0.035 * tenure
    + 0.018 * monthly_charges
    + 0.35 * support_calls
    - 0.055 * contract_months
    + 0.015 * age
)

probability = 1 / (1 + np.exp(-score))

# 4. Generate target variable
churn = np.random.binomial(1, probability)

# 5. Create DataFrame
df = pd.DataFrame({
    "age": age,
    "tenure": tenure,
    "monthly_charges": monthly_charges,
    "support_calls": support_calls,
    "contract_months": contract_months,
    "churn": churn
})

# 6. Save dataset
output_path = Path("data/raw/churn.csv")
output_path.parent.mkdir(parents=True, exist_ok=True)

df.to_csv(output_path, index=False)

print("Dataset created successfully!")
print(df.head())
print("\nDataset shape:", df.shape)
print("\nChurn distribution:")
print(df["churn"].value_counts())
