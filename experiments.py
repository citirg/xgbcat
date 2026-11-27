import json, sys, time
import numpy as np, pandas as pd, xgboost as xgb
from catboost import CatBoostClassifier, CatBoostRegressor
from sklearn.datasets import load_breast_cancer, load_diabetes
from sklearn.model_selection import StratifiedKFold, KFold, train_test_split
from sklearn.metrics import (accuracy_score, f1_score, roc_auc_score, log_loss,
                             mean_squared_error, mean_absolute_error, r2_score)

NT = 2
ADULT = "https://raw.githubusercontent.com/jbrownlee/Datasets/master/adult-all.csv"
HOUSING = "https://raw.githubusercontent.com/ageron/handson-ml2/master/datasets/housing/housing.csv"
ENC = {"xgb_ohe": "ohe", "xgb_cat": "cat", "cb": "str", "cb_ordered": "str"}


def load(name):
    if name == "adult":
        df = pd.read_csv(ADULT, header=None, skipinitialspace=True)
        df.columns = [f"f{i}" for i in range(14)] + ["y"]
        y = (df.pop("y").str.strip().str.rstrip(".") == ">50K").astype(int).values
        return df, y, [c for c in df if not pd.api.types.is_numeric_dtype(df[c])], "clf"
    if name == "california":
        df = pd.read_csv(HOUSING)
        return df, (df.pop("median_house_value") / 1e5).values, ["ocean_proximity"], "reg"
    if name == "breast":
        d = load_breast_cancer(as_frame=True)
        return d.data, d.target.values, [], "clf"
    d = load_diabetes(as_frame=True, scaled=False)
    return d.data, d.target.values.astype(float), [], "reg"


def encode(X, cats, how):
    X = X.copy()
    if how == "ohe":
        if cats:
            X = pd.get_dummies(X, columns=cats, dtype=np.uint8)
            X.columns = [str(c).replace("<", "lt").replace("[", "(").replace("]", ")") for c in X.columns]
        return X
    for c in cats:
        X[c] = X[c].astype(object).astype(str).astype(object)
        if how == "cat":
            X[c] = X[c].astype("category")
    return X


def model(lib, task, setting, seed, cats=None, bt=None):
    if lib.startswith("xgb"):
        kw = dict(tree_method="hist", n_jobs=NT, random_state=seed)
        if lib == "xgb_cat":
            kw["enable_categorical"] = True
        if setting == "mb":
            kw.update(n_estimators=500, learning_rate=0.1, max_depth=6)
        return (xgb.XGBClassifier if task == "clf" else xgb.XGBRegressor)(**kw)
    kw = dict(thread_count=NT, random_seed=seed, verbose=0, allow_writing_files=False)
    if cats:
        kw["cat_features"] = cats
    if bt:
        kw["boosting_type"] = bt
    if setting == "mb":
        kw.update(iterations=500, learning_rate=0.1, depth=6)
    return (CatBoostClassifier if task == "clf" else CatBoostRegressor)(**kw)


def score(m, task, X, y):
    t = time.perf_counter()
    if task == "clf":
        p = m.predict_proba(X)[:, 1]
        dt, yh = time.perf_counter() - t, (p >= 0.5).astype(int)
        return dict(acc=accuracy_score(y, yh), f1=f1_score(y, yh), auc=roc_auc_score(y, p),
                    logloss=log_loss(y, p), pred_time=dt)
    p = m.predict(X)
    return dict(rmse=float(np.sqrt(mean_squared_error(y, p))), mae=mean_absolute_error(y, p),
                r2=r2_score(y, p), pred_time=time.perf_counter() - t)


def bench(ds):
    X, y, cats, task = load(ds)
    rows = []
    for setting in ["oob", "mb"]:
        libs = ["xgb_ohe", "cb"] + (["xgb_cat"] if cats else []) + (["cb_ordered"] if setting == "mb" else [])
        for lib in libs:
            Xe = encode(X, cats, ENC[lib])
            for seed in [0, 1]:
                cv = (StratifiedKFold if task == "clf" else KFold)(5, shuffle=True, random_state=seed)
                for fold, (tr, te) in enumerate(cv.split(Xe, y)):
                    m = model(lib, task, setting, seed, cats if lib.startswith("cb") else None,
                              "Ordered" if lib == "cb_ordered" else None)
                    t = time.perf_counter()
                    m.fit(Xe.iloc[tr], y[tr])
                    r = dict(dataset=ds, setting=setting, model=lib, seed=seed, fold=fold,
                             fit_time=time.perf_counter() - t)
                    r.update(score(m, task, Xe.iloc[te], y[te]))
                    rows.append(r)
                    print(r, flush=True)
    return rows


def curves():
    out = {}
    for ds, mx, mc in [("adult", "logloss", "Logloss"), ("california", "rmse", "RMSE")]:
        X, y, cats, task = load(ds)
        tr, te = train_test_split(np.arange(len(y)), test_size=0.2, random_state=0,
                                  stratify=y if task == "clf" else None)
        Xo, Xs = encode(X, cats, "ohe"), encode(X, cats, "str")
        a = model("xgb_ohe", task, "mb", 0).set_params(eval_metric=mx)
        a.fit(Xo.iloc[tr], y[tr], eval_set=[(Xo.iloc[tr], y[tr]), (Xo.iloc[te], y[te])], verbose=False)
        b = model("cb", task, "mb", 0, cats).set_params(eval_metric=mc)
        b.fit(Xs.iloc[tr], y[tr], eval_set=[(Xs.iloc[tr], y[tr]), (Xs.iloc[te], y[te])])
        ea, eb = a.evals_result(), b.get_evals_result()
        out[ds] = dict(xgb_train=ea["validation_0"][mx], xgb_test=ea["validation_1"][mx],
                       cb_train=eb["validation_0"][mc], cb_test=eb["validation_1"][mc])
    return out


def synth():
    rows = []
    for K in [10, 30, 100, 300, 1000, 3000]:
        for seed in range(5):
            rng = np.random.default_rng(seed)
            c, e, x = rng.integers(0, K, 12000), rng.normal(0, 1, K), rng.normal(0, 1, (12000, 4))
            z = 1.5 * e[c] + x[:, 0] - 0.5 * x[:, 1] + 0.5 * x[:, 2] * x[:, 3]
            y = (rng.random(12000) < 1 / (1 + np.exp(-z))).astype(int)
            X = pd.DataFrame(x, columns=["x0", "x1", "x2", "x3"])
            X["c"] = ["L" + str(v) for v in c]
            tr, te = train_test_split(np.arange(12000), test_size=1 / 3, random_state=seed, stratify=y)
            for lib in ["xgb_ohe", "xgb_cat", "cb"]:
                Xe = encode(X, ["c"], ENC[lib])
                m = model(lib, "clf", "mb", seed, ["c"] if lib == "cb" else None)
                t = time.perf_counter()
                m.fit(Xe.iloc[tr], y[tr])
                ft = time.perf_counter() - t
                rows.append(dict(K=K, seed=seed, model=lib, fit_time=ft,
                                 auc=roc_auc_score(y[te], m.predict_proba(Xe.iloc[te])[:, 1])))
                print(rows[-1], flush=True)
    return rows


if __name__ == "__main__":
    name = sys.argv[1]
    res = curves() if name == "curves" else synth() if name == "synth" else bench(name)
    json.dump(res, open(f"res_{name}.json", "w"))
