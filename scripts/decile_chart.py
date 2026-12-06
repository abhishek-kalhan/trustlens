import matplotlib.pyplot as plt

formulas = ["Plain hit rate", "Baseline-relative\n(Bar-Haim)", "True skill statistic\n(Peirce)"]
separation_pp = [1.53, 1.08, 0.11]

fig, ax = plt.subplots(figsize=(7, 5))
ax.bar(formulas, separation_pp, color="#55a868")
ax.set_ylabel("Decile separation (percentage points)")
ax.set_title("Trust formula comparison (walk-forward, min_calls=5)")
plt.tight_layout()
plt.savefig("trustlens-decile-chart.png", dpi=150)