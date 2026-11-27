import json
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import wilcoxon

DS = ["breast", "diabetes", "california", "adult"]
PRIMARY = {"adult": "auc", "breast": "auc", "california": "rmse", "diabetes": "rmse"}
C = {"xgb_ohe": "#257de0", "xgb_cat": "#f47230", "cb": "#00b894"}
N = {"xgb_ohe": "XGBoost (one-hot)", "xgb_cat": "XGBoost (native cat.)", "cb": "CatBoost"}

df = pd.concat([pd.DataFrame(json.load(open(f"res_{d}.json"))) for d in DS])
cols = [c for c in ["acc", "f1", "auc", "logloss", "rmse", "mae", "r2", "fit_time", "pred_time"] if c in df]
g = df.groupby(["dataset", "setting", "model"])[cols]
print(g.mean().round(4).to_string())
print(g.std().round(4).to_string())
for (ds, st), sub in df.groupby(["dataset", "setting"]):
    piv = sub.pivot_table(index=["seed", "fold"], columns="model", values=PRIMARY[ds])
    for a, b in [("xgb_ohe", "cb"), ("xgb_cat", "cb"), ("xgb_ohe", "xgb_cat"), ("cb", "cb_ordered")]:
        if a in piv and b in piv:
            d = piv[a] - piv[b]
            p = wilcoxon(piv[a], piv[b]).pvalue if (d != 0).any() else 1.0
            print(f"{ds} {st} {a} vs {b}: mean diff {d.mean():+.5f}, p={p:.4f}")

fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9), sharey=True)
for ax, st in zip(axes, ["oob", "mb"]):
    for k, m in enumerate(C):
        v = [df[(df.dataset == d) & (df.setting == st) & (df.model == m)].fit_time.mean() for d in DS]
        ax.bar(np.arange(4) + (k - 1) * 0.26, v, 0.23, color=C[m], label=N[m])
    ax.set_yscale("log"); ax.set_xticks(np.arange(4)); ax.set_xticklabels(DS); ax.set_title(st.upper())
axes[0].set_ylabel("training time per fold (s)"); axes[0].legend(frameon=False, fontsize=7)
fig.tight_layout(); fig.savefig("fig_time.png", dpi=300)

cv = json.load(open("res_curves.json"))
fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8))
for ax, ds in zip(axes, ["adult", "california"]):
    c = cv[ds]
    for k, col in [("xgb", C["xgb_ohe"]), ("cb", C["cb"])]:
        ax.plot(c[k + "_test"], color=col, label=k + " test")
        ax.plot(c[k + "_train"], color=col, ls="--", label=k + " train")
    ax.set_ylim(min(c["xgb_train"]) * 0.9, c["cb_test"][20] * 1.15)
    ax.set_xlabel("trees"); ax.set_title(ds)
axes[1].legend(frameon=False, fontsize=7)
fig.tight_layout(); fig.savefig("fig_curves.png", dpi=300)

s = pd.DataFrame(json.load(open("res_synth.json")))
a = s.groupby(["K", "model"]).agg(auc=("auc", "mean"), sd=("auc", "std"), t=("fit_time", "mean")).reset_index()
print(a.pivot(index="K", columns="model", values=["auc", "sd", "t"]).round(4).to_string())
fig, ax = plt.subplots(figsize=(4.6, 2.9))
for m in C:
    q = a[a.model == m]
    ax.plot(q.K, q.auc, color=C[m], marker="o", label=N[m])
ax.set_xscale("log"); ax.set_xlabel("K"); ax.set_ylabel("test AUC"); ax.legend(frameon=False, fontsize=7)
fig.tight_layout(); fig.savefig("fig_synth.png", dpi=300)
