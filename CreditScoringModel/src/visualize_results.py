
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

BASE_DIR = Path(__file__).resolve().parents[1]

# Load model comparison results
results = pd.read_csv(BASE_DIR / "model_results.csv")

sns.set_theme(style="whitegrid")

# 1. Model accuracy comparison
plt.figure(figsize=(9, 5))
sns.barplot(data=results, x="Model", y="Accuracy")
plt.title("Model Accuracy Comparison")
plt.ylabel("Accuracy")
plt.xlabel("Machine Learning Models")
plt.ylim(0, 1)
plt.xticks(rotation=15)
plt.tight_layout()
plt.savefig(BASE_DIR / "accuracy_comparison.png", dpi=300)
plt.show()

# 2. Compare all evaluation metrics
metrics = ["Accuracy", "Precision", "Recall", "F1 Score", "ROC-AUC"]

results_melted = results.melt(
    id_vars="Model",
    value_vars=metrics,
    var_name="Metric",
    value_name="Score"
)

plt.figure(figsize=(11, 6))
sns.barplot(
    data=results_melted,
    x="Metric",
    y="Score",
    hue="Model"
)
plt.title("Complete Model Performance Comparison")
plt.ylim(0, 1)
plt.tight_layout()
plt.savefig(BASE_DIR / "model_metrics_comparison.png", dpi=300)
plt.show()

print("Visualizations generated successfully!")
print("Saved inside:", BASE_DIR)
