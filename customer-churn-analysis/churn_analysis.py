from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

BASE_DIR = Path(__file__).resolve().parent
df = pd.read_csv(BASE_DIR / "data" / "customer_churn.csv")
out = BASE_DIR / "outputs"
out.mkdir(exist_ok=True)

overall_churn = df["churn"].mean()
print(f"Overall churn rate: {overall_churn:.2%}")

contract_summary = (
    df.groupby("contract_type")
      .agg(customers=("customer_id", "count"), churn_rate=("churn", "mean"))
      .reset_index()
      .sort_values("churn_rate", ascending=False)
)

tenure_bins = pd.cut(
    df["tenure_months"],
    bins=[0, 12, 24, 48, 72],
    labels=["0-12", "13-24", "25-48", "49-72"]
)
tenure_summary = (
    df.assign(tenure_group=tenure_bins)
      .groupby("tenure_group", observed=False)
      .agg(customers=("customer_id", "count"), churn_rate=("churn", "mean"))
      .reset_index()
)

contract_summary.to_csv(out / "churn_by_contract.csv", index=False)
tenure_summary.to_csv(out / "churn_by_tenure.csv", index=False)

plt.figure(figsize=(8, 5))
plt.bar(contract_summary["contract_type"], contract_summary["churn_rate"])
plt.title("Churn Rate by Contract Type")
plt.xlabel("Contract Type")
plt.ylabel("Churn Rate")
plt.tight_layout()
plt.savefig(out / "churn_by_contract.png", dpi=150)
plt.close()

print("\nChurn by contract:")
print(contract_summary.to_string(index=False))

print("\nSuggested business action:")
print("Prioritize retention campaigns for month-to-month customers with frequent support calls or late payments.")
