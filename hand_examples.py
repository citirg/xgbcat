import numpy as np
import xgboost as xgb

x = np.array([1, 2, 3, 4, 5, 6.0])
y = np.array([1.2, 1.0, 1.4, 3.1, 2.9, 3.3])
y0, lam = y.mean(), 1.0
g, h = y0 - y, np.ones_like(y)
for thr in [1.5, 2.5, 3.5, 4.5, 5.5]:
    L = x < thr
    GL, HL, GR, HR = g[L].sum(), h[L].sum(), g[~L].sum(), h[~L].sum()
    gain = 0.5 * (GL**2 / (HL + lam) + GR**2 / (HR + lam) - (GL + GR) ** 2 / (HL + HR + lam))
    print(f"x<{thr}: GL={GL:.2f} GR={GR:.2f} wL={-GL/(HL+lam):.4f} wR={-GR/(HR+lam):.4f} gain={gain:.4f}")
m = xgb.XGBRegressor(n_estimators=1, max_depth=1, learning_rate=0.3, reg_lambda=1,
                     base_score=y0, tree_method="exact", min_child_weight=0)
m.fit(x.reshape(-1, 1), y)
print("xgboost:", m.predict(x.reshape(-1, 1)).round(4))

cat, t, a, p = list("ABAABA"), np.array([1, 0, 1, 0, 1, 1]), 1.0, 0.5
for i in range(6):
    same = [j for j in range(6) if cat[j] == cat[i]]
    prev = [j for j in same if j < i]
    greedy = (t[same].sum() + a * p) / (len(same) + a)
    ordered = (t[prev].sum() + a * p) / (len(prev) + a)
    print(f"{i+1} {cat[i]} {t[i]} greedy={greedy:.4f} ordered={ordered:.4f}")
