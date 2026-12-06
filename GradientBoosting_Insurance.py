"""Обучение моделей для приложения: Medical Cost Personal Dataset (Kaggle), регрессия.

Задача: по возрасту, полу, ИМТ, числу детей, курению и региону предсказать годовые медицинские расходы
по страховке (charges, $).

Алгоритм один - градиентный бустинг (GradientBoostingRegressor), три конфигурации гиперпараметров:
 simple   - 60 деревьев глубины 1 (пни): модель без взаимодействий признаков, недообучение;
 balanced - 300 деревьев глубины 3, шаг 0,05, подвыборка 80 %, лист от 10 человек: золотая середина;
 complex  - 800 деревьев глубины 6, шаг 0,1, лист от 1 человека: модель запоминает выборку, переобучение.

Запуск:
    python GradientBoosting_Insurance.py --data data/insurance.csv

Сохраняет в artifacts/:
 preprocessor.joblib          - кодирование категориальных признаков (обучено на train);
 model_<конфигурация>.joblib   - три обученные модели;
 meta.json                    - схема признаков (диапазоны, категории), гиперпараметры, метрики, важность признаков;
 test_predictions.csv         - прогнозы всех моделей на тесте (для графика в приложении).
Приложение (app.py) только загружает эти файлы и ничего не обучает.
"""
from __future__ import annotations

import argparse
import json
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.preprocessing import OneHotEncoder

TARGET = "charges"
NUMERIC = ["age", "bmi", "children"]
CATEGORICAL = ["sex", "smoker", "region"]

CONFIGS = {
    "simple": {
        "title": "Простая (пни, недообучение)",
        "about": "60 деревьев глубины 1: каждый признак влияет сам по себе, взаимодействий нет",
        "params": {"n_estimators": 60, "max_depth": 1, "learning_rate": 0.1, "subsample": 1.0, "min_samples_leaf": 1},
    },
    "balanced": {
        "title": "Сбалансированная (рекомендуемая)",
        "about": "300 деревьев глубины 3, шаг 0,05, подвыборка 80 %, в листе не меньше 10 человек",
        "params": {"n_estimators": 300, "max_depth": 3, "learning_rate": 0.05, "subsample": 0.8, "min_samples_leaf": 10},
    },
    "complex": {
        "title": "Сложная (глубокие деревья, переобучение)",
        "about": "800 деревьев глубины 6, шаг 0,1, в листе может быть 1 человек",
        "params": {"n_estimators": 800, "max_depth": 6, "learning_rate": 0.1, "subsample": 1.0, "min_samples_leaf": 1},
    },
}


def parse_args():
    p = argparse.ArgumentParser(description="Обучение трёх конфигураций градиентного бустинга")
    p.add_argument("--data", default="data/insurance.csv")
    p.add_argument("--out", default="artifacts")
    p.add_argument("--test-size", type=float, default=0.2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--no-show", action="store_true", help="не открывать окна графиков")
    return p.parse_args()


def scores(y, p):
    return {"R2": r2_score(y, p), "MAE": mean_absolute_error(y, p),
            "RMSE": float(np.sqrt(mean_squared_error(y, p))), "MAPE_%": 100 * mean_absolute_percentage_error(y, p)}


def main():
    a = parse_args()
    t0 = time.time()
    out = Path(a.out)
    out.mkdir(exist_ok=True)

    df = pd.read_csv(a.data)
    n0 = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    for c in CATEGORICAL:
        df[c] = df[c].str.strip().str.lower()
    print(f"данные: {n0} строк, после удаления дублей {len(df)}; признаков {len(NUMERIC + CATEGORICAL)}")
    print(df.describe(include="all").T[["count", "unique", "mean", "min", "max"]].to_string())

    X, y = df[NUMERIC + CATEGORICAL], df[TARGET]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=a.test_size, random_state=a.seed,
                                              stratify=df["smoker"])
    print(f"\nобучение {len(X_tr)}, тест {len(X_te)}")

    prep = ColumnTransformer([("num", "passthrough", NUMERIC),
                              ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL)])
    prep.fit(X_tr)
    joblib.dump(prep, out / "preprocessor.joblib")
    names = list(prep.get_feature_names_out())
    Xt_tr, Xt_te = prep.transform(X_tr), prep.transform(X_te)

    meta = {"target": TARGET, "numeric": NUMERIC, "categorical": CATEGORICAL,
            "schema": {
                **{c: {"type": "number", "min": float(df[c].min()), "max": float(df[c].max()),
                       "median": float(df[c].median())} for c in NUMERIC},
                **{c: {"type": "category", "values": sorted(df[c].unique().tolist())} for c in CATEGORICAL}},
            "target_quantiles": {str(q): float(df[TARGET].quantile(q)) for q in [0.1, 0.25, 0.5, 0.75, 0.9]},
            "target_percentiles": np.percentile(df[TARGET], np.arange(101)).round(2).tolist(),
            "target_hist": np.histogram(df[TARGET], bins=30)[0].tolist(),
            "target_hist_edges": np.histogram(df[TARGET], bins=30)[1].round(2).tolist(),
            "configs": {}, "versions": {"sklearn": sklearn.__version__, "pandas": pd.__version__,
                                        "numpy": np.__version__},
            "rows": {"train": len(X_tr), "test": len(X_te)}}
    preds = pd.DataFrame({"actual": y_te.values, "smoker": X_te["smoker"].values})

    kf = KFold(5, shuffle=True, random_state=a.seed)
    rows = []
    for key, cfg in CONFIGS.items():
        model = GradientBoostingRegressor(random_state=a.seed, **cfg["params"])
        cv_mae = -cross_val_score(GradientBoostingRegressor(random_state=a.seed, **cfg["params"]), Xt_tr, y_tr,
                                  cv=kf, scoring="neg_mean_absolute_error")
        model.fit(Xt_tr, y_tr)
        joblib.dump(model, out / f"model_{key}.joblib")
        tr, te = scores(y_tr, model.predict(Xt_tr)), scores(y_te, model.predict(Xt_te))
        preds[key] = model.predict(Xt_te).round(2)
        imp = pd.Series(model.feature_importances_, index=names)
        imp_orig = {c: float(imp[[n for n in names if n.split("__")[1].startswith(c)]].sum()) for c in NUMERIC + CATEGORICAL}
        meta["configs"][key] = {"title": cfg["title"], "about": cfg["about"], "params": cfg["params"],
                                "train": {k: round(float(v), 4) for k, v in tr.items()},
                                "test": {k: round(float(v), 4) for k, v in te.items()},
                                "cv_mae": round(float(cv_mae.mean()), 2), "cv_mae_std": round(float(cv_mae.std()), 2),
                                "importance": {k: round(v, 4) for k, v in sorted(imp_orig.items(), key=lambda t: -t[1])}}
        rows.append({"config": key, "train_R2": tr["R2"], "test_R2": te["R2"], "train_MAE": tr["MAE"],
                     "test_MAE": te["MAE"], "test_RMSE": te["RMSE"], "test_MAPE_%": te["MAPE_%"],
                     "cv_MAE": cv_mae.mean(), "cv_MAE_std": cv_mae.std()})

    with open(out / "meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    preds.to_csv(out / "test_predictions.csv", index=False)
    res = pd.DataFrame(rows).set_index("config")
    print("\nкачество конфигураций:\n" + res.round(3).to_string())
    print("\nважность признаков (сумма по закодированным столбцам):")
    print(pd.DataFrame({k: v["importance"] for k, v in meta["configs"].items()}).round(3).to_string())

    fig, ax = plt.subplots(1, 3, figsize=(16, 5), sharex=True, sharey=True)
    lim = [0, max(preds.actual.max(), preds[list(CONFIGS)].max().max()) * 1.05]
    for i, key in enumerate(CONFIGS):
        for sm, col in [("no", "#2f7d6d"), ("yes", "#c0392b")]:
            m = preds.smoker == sm
            ax[i].scatter(preds.actual[m], preds[key][m], s=10, alpha=0.6, color=col, label=f"smoker={sm}")
        ax[i].plot(lim, lim, "k--", lw=1)
        ax[i].set_title(f"{key}: test R2 {res.loc[key, 'test_R2']:.3f}, MAE {res.loc[key, 'test_MAE']:.0f}")
        ax[i].set_xlabel("actual charges, $")
    ax[0].set_ylabel("predicted charges, $")
    ax[0].legend()
    fig.tight_layout()
    fig.savefig(out / "test_actual_vs_pred.png", dpi=90)

    fig2, ax2 = plt.subplots(figsize=(8, 4.5))
    x = np.arange(len(CONFIGS))
    ax2.bar(x - 0.2, res.train_MAE, 0.4, label="train MAE")
    ax2.bar(x + 0.2, res.test_MAE, 0.4, label="test MAE")
    ax2.set_xticks(x, list(CONFIGS))
    ax2.set_ylabel("MAE, $")
    ax2.set_title("Train vs test error by configuration")
    ax2.legend()
    fig2.tight_layout()
    fig2.savefig(out / "train_vs_test.png", dpi=90)

    print(f"\nсохранено в {out.resolve()} за {time.time() - t0:.0f} с; приложение: streamlit run app.py")
    if not a.no_show:
        plt.show()


if __name__ == "__main__":
    main()
