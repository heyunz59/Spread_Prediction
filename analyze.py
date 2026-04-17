import numpy as np
from models.cascade_model import load_samples

TEST_JSON_PATH = "data/processed/test_samples.json"

samples = load_samples(TEST_JSON_PATH)

# 提取 label_increment
labels = [s["label_increment"] for s in samples]
labels = np.array(labels, dtype=float)

print("===== Label Statistics =====")
print(f"Count: {len(labels)}")
print(f"Mean: {labels.mean():.2f}")
print(f"Median: {np.median(labels):.2f}")
print(f"Min: {labels.min():.2f}")
print(f"Max: {labels.max():.2f}")
print(f"Std: {labels.std():.2f}")

# 分位数（非常重要）
print("\n===== Percentiles =====")
for p in [50, 75, 90, 95, 99]:
    print(f"P{p}: {np.percentile(labels, p):.2f}")