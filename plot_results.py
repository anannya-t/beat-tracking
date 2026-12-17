import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv("gtzan_results_no_dbn.csv")

confusion = pd.crosstab(
    df["true_meter"],
    df["predicted_meter"].fillna("Missing")
)

plt.figure(figsize=(8, 6))

sns.heatmap(
    confusion,
    annot=True,
    fmt="d",
    cmap="Blues"
)

plt.xlabel("Predicted Meter")
plt.ylabel("Actual Meter")
plt.title("Beat This: GTZAN Meter Confusion Matrix")

plt.tight_layout()
plt.show()