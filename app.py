"""Приложение: прогноз медицинских расходов по страховке (Medical Cost Personal Dataset, Kaggle).

Один алгоритм - градиентный бустинг - в трёх конфигурациях гиперпараметров. Модели обучены заранее
скриптом GradientBoosting_Insurance.py и лежат в artifacts/; приложение их только загружает.

Запуск:  streamlit run app.py
"""
from __future__ import annotations

import io
import json
from pathlib import Path

import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st

ART = Path(__file__).parent / "artifacts"
FEATURES = ["age", "sex", "bmi", "children", "smoker", "region"]
HARD = {"age": (0, 120), "bmi": (10, 80), "children": (0, 20)}          # за этими границами - ошибка ввода
COL_ALIASES = {"age": ["age", "возраст"], "sex": ["sex", "gender", "пол"], "bmi": ["bmi", "имт", "индекс массы тела"],
               "children": ["children", "kids", "дети", "детей"], "smoker": ["smoker", "smoking", "курение", "курит"],
               "region": ["region", "регион"], "charges": ["charges", "расходы", "стоимость"]}
VALUE_ALIASES = {
    "sex": {"male": "male", "m": "male", "man": "male", "м": "male", "муж": "male", "мужской": "male", "мужчина": "male",
            "female": "female", "f": "female", "woman": "female", "ж": "female", "жен": "female", "женский": "female",
            "женщина": "female"},
    "smoker": {"yes": "yes", "y": "yes", "1": "yes", "true": "yes", "да": "yes", "курит": "yes",
               "no": "no", "n": "no", "0": "no", "false": "no", "нет": "no", "не курит": "no"},
    "region": {"northeast": "northeast", "north east": "northeast", "ne": "northeast", "северо-восток": "northeast",
               "northwest": "northwest", "north west": "northwest", "nw": "northwest", "северо-запад": "northwest",
               "southeast": "southeast", "south east": "southeast", "se": "southeast", "юго-восток": "southeast",
               "southwest": "southwest", "south west": "southwest", "sw": "southwest", "юго-запад": "southwest"},
}
RU = {"age": "Возраст", "sex": "Пол", "bmi": "ИМТ", "children": "Дети", "smoker": "Курение", "region": "Регион"}
REGION_RU = {"northeast": "северо-восток", "northwest": "северо-запад", "southeast": "юго-восток", "southwest": "юго-запад"}
MAX_ROWS = 10_000


# ---------------------------------------------------------------- загрузка артефактов
@st.cache_resource
def load_artifacts():
    meta = json.loads((ART / "meta.json").read_text(encoding="utf-8"))
    prep = joblib.load(ART / "preprocessor.joblib")
    models = {k: joblib.load(ART / f"model_{k}.joblib") for k in meta["configs"]}
    test = pd.read_csv(ART / "test_predictions.csv")
    return meta, prep, models, test


def predict(prep, model, X: pd.DataFrame) -> np.ndarray:
    return np.clip(model.predict(prep.transform(X[FEATURES])), 0, None)


# ---------------------------------------------------------------- проверка и приведение данных
def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    rename = {}
    for col in df.columns:
        key = str(col).strip().lower()
        for target, names in COL_ALIASES.items():
            if key in names:
                rename[col] = target
    return df.rename(columns=rename)


def prepare(df: pd.DataFrame, schema: dict):
    """Проверяет данные и приводит их к формату модели.
    Возвращает: годные строки, таблицу ошибок по строкам, список предупреждений."""
    df = normalize_columns(df.copy())
    missing = [c for c in FEATURES if c not in df.columns]
    if missing:
        raise ValueError("нет обязательных столбцов: " + ", ".join(missing) +
                         ". Нужны: " + ", ".join(FEATURES) + " (можно по-русски: возраст, пол, имт, дети, курение, регион)")
    out = df.copy()
    problems = {i: [] for i in df.index}
    for c in ["age", "bmi", "children"]:
        raw = df[c].astype(str).str.strip().str.replace(",", ".", regex=False)
        num = pd.to_numeric(raw, errors="coerce")
        lo, hi = HARD[c]
        for i in df.index:
            v = num[i]
            if pd.isna(v):
                problems[i].append(f"{RU[c]}: не число ('{df[c][i]}')")
            elif not lo <= v <= hi:
                problems[i].append(f"{RU[c]}: {v:g} вне допустимых {lo}-{hi}")
            elif c in ("age", "children") and v != int(v):
                problems[i].append(f"{RU[c]}: должно быть целым ({v:g})")
        out[c] = num
    for c in ["sex", "smoker", "region"]:
        raw = df[c].astype(str).str.strip().str.lower().str.replace("_", " ", regex=False)
        mapped = raw.map(VALUE_ALIASES[c])
        for i in df.index:
            if pd.isna(mapped[i]):
                problems[i].append(f"{RU[c]}: непонятное значение '{df[c][i]}' "
                                   f"(ожидается: {', '.join(schema[c]['values'])})")
        out[c] = mapped
    bad = {i: p for i, p in problems.items() if p}
    errors = pd.DataFrame([{"строка файла": i + 2, "ошибки": "; ".join(p)} for i, p in bad.items()])
    good = out.drop(index=list(bad)).copy()
    warns = []
    for c in ["age", "bmi", "children"]:
        lo, hi = schema[c]["min"], schema[c]["max"]
        n = int(((good[c] < lo) | (good[c] > hi)).sum())
        if n:
            warns.append(f"{RU[c]}: вне диапазона обучающих данных ({lo:g}-{hi:g}), строк: {n}. "
                         f"Прогноз для них менее надёжен")
    if len(good):
        good["age"] = good["age"].astype(int)
        good["children"] = good["children"].astype(int)
    return good, errors, warns


def read_file(up) -> pd.DataFrame:
    name = up.name.lower()
    data = up.getvalue()
    if not data:
        raise ValueError("файл пустой")
    if name.endswith((".xlsx", ".xls")):
        return pd.read_excel(io.BytesIO(data))
    for enc in ("utf-8-sig", "cp1251"):
        try:
            return pd.read_csv(io.BytesIO(data), sep=None, engine="python", encoding=enc)
        except UnicodeDecodeError:
            continue
    raise ValueError("не удалось прочитать файл: сохраните его как CSV в UTF-8 или как XLSX")


# ---------------------------------------------------------------- графики
def configs_chart(preds: dict, chosen: str, meta: dict):
    d = pd.DataFrame({"конфигурация": [meta["configs"][k]["title"].split(" (")[0] for k in preds],
                      "прогноз": list(preds.values()),
                      "выбрана": [k == chosen for k in preds]})
    return alt.Chart(d).mark_bar().encode(
        x=alt.X("прогноз:Q", title="прогноз, $"),
        y=alt.Y("конфигурация:N", sort=None, title=None, axis=alt.Axis(labelLimit=200)),
        color=alt.condition("datum.выбрана", alt.value("#2f7d6d"), alt.value("#9aa5b1")),
        tooltip=["конфигурация", alt.Tooltip("прогноз:Q", format=",.0f")]).properties(height=140)


def age_curve(prep, model, row: pd.Series):
    ages = np.arange(18, 65)
    frames = []
    for sm in ["no", "yes"]:
        X = pd.DataFrame([row[FEATURES]] * len(ages))
        X["age"], X["smoker"] = ages, sm
        frames.append(pd.DataFrame({"возраст": ages, "прогноз": predict(prep, model, X),
                                    "курение": "курит" if sm == "yes" else "не курит"}))
    d = pd.concat(frames)
    lines = alt.Chart(d).mark_line().encode(
        x=alt.X("возраст:Q", title="возраст"), y=alt.Y("прогноз:Q", title="прогноз, $"),
        color=alt.Color("курение:N", scale=alt.Scale(domain=["не курит", "курит"], range=["#2f7d6d", "#c0392b"])),
        tooltip=["возраст", "курение", alt.Tooltip("прогноз:Q", format=",.0f")])
    rule = alt.Chart(pd.DataFrame({"возраст": [int(row["age"])]})).mark_rule(strokeDash=[4, 4]).encode(x="возраст:Q")
    return (lines + rule).properties(height=260)


def position_chart(meta: dict, value: float):
    edges, counts = meta["target_hist_edges"], meta["target_hist"]
    d = pd.DataFrame({"от": edges[:-1], "до": edges[1:], "человек": counts})
    bars = alt.Chart(d).mark_bar(color="#9aa5b1").encode(
        x=alt.X("от:Q", title="расходы в обучающих данных, $"), x2="до:Q", y=alt.Y("человек:Q", title="человек"),
        y2=alt.datum(0))
    rule = alt.Chart(pd.DataFrame({"x": [value]})).mark_rule(color="#2f7d6d", size=3).encode(x="x:Q")
    return (bars + rule).properties(height=200)


def importance_chart(meta: dict, key: str):
    imp = meta["configs"][key]["importance"]
    d = pd.DataFrame({"признак": [RU[k] for k in imp], "важность": list(imp.values())})
    return alt.Chart(d).mark_bar(color="#2f7d6d").encode(
        x=alt.X("важность:Q", axis=alt.Axis(format="%")), y=alt.Y("признак:N", sort="-x", title=None),
        tooltip=["признак", alt.Tooltip("важность:Q", format=".1%")]).properties(height=200)


# ---------------------------------------------------------------- интерфейс
st.set_page_config(page_title="Прогноз медицинских расходов", page_icon="🩺", layout="wide")
try:
    meta, prep, models, test = load_artifacts()
except Exception as e:     # нет файлов или другая версия библиотек
    st.error(f"Не удалось загрузить сохранённые модели из папки artifacts: {e}")
    st.info("Переобучите модели под свои версии библиотек: `python GradientBoosting_Insurance.py --no-show`, "
            "затем перезапустите приложение.")
    st.stop()
schema = meta["schema"]

st.title("🩺 Прогноз медицинских расходов по страховке")
st.caption("Данные: Kaggle Medical Cost Personal Dataset (1 337 застрахованных в США). Модель: градиентный бустинг "
           "в трёх конфигурациях, обучен заранее. Результат - годовые медицинские расходы в долларах.")

with st.sidebar:
    st.header("Модель")
    keys = list(meta["configs"])
    chosen = st.radio("Конфигурация", keys, index=keys.index("balanced"),
                      format_func=lambda k: meta["configs"][k]["title"])
    c = meta["configs"][chosen]
    st.caption(c["about"])
    m1, m2 = st.columns(2)
    m1.metric("R² на тесте", f"{c['test']['R2']:.3f}")
    m2.metric("MAE на тесте", f"${c['test']['MAE']:,.0f}")
    st.caption(f"На обучающих данных: R² {c['train']['R2']:.3f}, MAE ${c['train']['MAE']:,.0f}")
    st.caption("Гиперпараметры")
    st.json(c["params"], expanded=False)

tab1, tab2, tab3 = st.tabs(["✍️ Ввод вручную", "📄 Загрузка файла", "ℹ️ О моделях"])

with tab1:
    with st.form("person"):
        a1, a2, a3 = st.columns(3)
        age = a1.number_input("Возраст, лет", 1, 100, 39, help="В обучающих данных 18-64 года")
        sex = a2.selectbox("Пол", ["male", "female"], format_func={"male": "мужской", "female": "женский"}.get)
        children = a3.number_input("Детей на страховке", 0, 10, 1)
        b1, b2, b3 = st.columns(3)
        bmi_mode = b1.radio("Индекс массы тела", ["ввести ИМТ", "рассчитать по росту и весу"])
        bmi_in = b1.number_input("ИМТ, кг/м²", 10.0, 70.0, 30.4, step=0.1)
        height = b2.number_input("Рост, см (если ИМТ по росту и весу)", 100, 230, 175)
        weight = b3.number_input("Вес, кг (если ИМТ по росту и весу)", 30, 250, 85)
        d1, d2 = st.columns(2)
        smoker = d1.radio("Курит", ["no", "yes"], horizontal=True, format_func={"no": "нет", "yes": "да"}.get)
        region = d2.selectbox("Регион США", schema["region"]["values"], format_func=REGION_RU.get)
        go = st.form_submit_button("Рассчитать", type="primary")

    if go:
        bmi = bmi_in if bmi_mode == "ввести ИМТ" else round(weight / (height / 100) ** 2, 2)
        raw = pd.DataFrame([{"age": age, "sex": sex, "bmi": bmi, "children": children, "smoker": smoker,
                             "region": region}])
        good, errors, warns = prepare(raw, schema)
        if len(errors):
            st.error("Проверьте ввод: " + errors["ошибки"].iloc[0])
        else:
            for w in warns:
                st.warning(w.replace(", строк: 1.", "."))
            row = good.iloc[0]
            all_preds = {k: float(predict(prep, m, good)[0]) for k, m in models.items()}
            val = all_preds[chosen]
            share = float(np.interp(val, meta["target_percentiles"], np.arange(101))) / 100   # доля людей с меньшими расходами
            r1, r2, r3 = st.columns(3)
            r1.metric("Прогноз расходов в год", f"${val:,.0f}")
            r2.metric("Типичная ошибка модели (MAE)", f"±${c['test']['MAE']:,.0f}")
            r3.metric("ИМТ", f"{bmi:.1f}")
            st.caption(f"Конфигурация: {c['title']}. Прогноз выше, чем у ~{share:.0%} людей в данных "
                       f"(медиана ${meta['target_quantiles']['0.5']:,.0f}).")
            g1, g2 = st.columns(2)
            with g1:
                st.markdown("**Прогноз всех трёх конфигураций для этого человека**")
                st.altair_chart(configs_chart(all_preds, chosen, meta), width="stretch")
                st.markdown("**Где прогноз среди всех застрахованных**")
                st.altair_chart(position_chart(meta, val), width="stretch")
            with g2:
                st.markdown("**Как менялся бы прогноз с возрастом** (остальное как введено, пунктир - ваш возраст)")
                st.altair_chart(age_curve(prep, models[chosen], row), width="stretch")
                st.markdown("**Что сильнее всего влияет на прогноз** (важность признаков выбранной модели)")
                st.altair_chart(importance_chart(meta, chosen), width="stretch")

with tab2:
    st.write("Загрузите CSV или XLSX со столбцами **age, sex, bmi, children, smoker, region** "
             "(можно по-русски: возраст, пол, имт, дети, курение, регион). Если есть столбец **charges** "
             "с реальными расходами, приложение сравнит с ним прогноз.")
    template = pd.DataFrame([
        {"age": 25, "sex": "female", "bmi": 22.5, "children": 0, "smoker": "no", "region": "northwest"},
        {"age": 45, "sex": "male", "bmi": 31.2, "children": 2, "smoker": "yes", "region": "southeast"},
        {"age": 60, "sex": "female", "bmi": 27.8, "children": 1, "smoker": "no", "region": "northeast"}])
    st.download_button("Скачать шаблон CSV", template.to_csv(index=False).encode("utf-8"), "template.csv", "text/csv")
    up = st.file_uploader("Файл с данными", type=["csv", "xlsx", "xls"])
    if up is not None:
        try:
            raw = read_file(up)
            if raw.empty:
                raise ValueError("в файле нет строк с данными")
            if len(raw) > MAX_ROWS:
                st.warning(f"В файле {len(raw)} строк, обработаны первые {MAX_ROWS}.")
                raw = raw.head(MAX_ROWS)
            good, errors, warns = prepare(raw, schema)
        except Exception as e:
            st.error(f"Файл не подходит: {e}")
        else:
            st.success(f"Прочитано строк: {len(raw)}, годных: {len(good)}, с ошибками: {len(errors)}.")
            for w in warns:
                st.warning(w)
            if len(errors):
                with st.expander(f"Строки с ошибками ({len(errors)}) - они пропущены"):
                    st.dataframe(errors, hide_index=True, width="stretch")
            if len(good):
                res = good[FEATURES].copy()
                res["prediction"] = predict(prep, models[chosen], good).round(2)
                if "charges" in good.columns:
                    res["charges"] = pd.to_numeric(good["charges"], errors="coerce")
                    res["error"] = (res["prediction"] - res["charges"]).round(2)
                    ok = res["charges"].notna()
                    if ok.any():
                        e1, e2 = st.columns(2)
                        e1.metric("MAE на вашем файле", f"${res.loc[ok, 'error'].abs().mean():,.0f}")
                        ss = ((res.loc[ok, "charges"] - res.loc[ok, "charges"].mean()) ** 2).sum()
                        if ss > 0:
                            e2.metric("R² на вашем файле", f"{1 - (res.loc[ok, 'error'] ** 2).sum() / ss:.3f}")
                st.dataframe(res, hide_index=True, width="stretch")
                st.download_button("Скачать результат CSV", res.to_csv(index=False).encode("utf-8"),
                                   "predictions.csv", "text/csv")
                h = res.assign(курение=res.smoker.map({"yes": "курит", "no": "не курит"}))
                st.markdown("**Распределение прогнозов**")
                st.altair_chart(alt.Chart(h).mark_bar(opacity=0.8).encode(
                    x=alt.X("prediction:Q", bin=alt.Bin(maxbins=30), title="прогноз, $"),
                    y=alt.Y("count():Q", title="человек"),
                    color=alt.Color("курение:N", scale=alt.Scale(domain=["не курит", "курит"],
                                                                 range=["#2f7d6d", "#c0392b"]))).properties(height=260),
                    width="stretch")
                if "error" in res and res["charges"].notna().any():
                    st.markdown("**Прогноз против реальных расходов**")
                    st.altair_chart(alt.Chart(h.dropna(subset=["charges"])).mark_circle(size=40, opacity=0.6).encode(
                        x=alt.X("charges:Q", title="реальные расходы, $"), y=alt.Y("prediction:Q", title="прогноз, $"),
                        color=alt.Color("курение:N", scale=alt.Scale(domain=["не курит", "курит"],
                                                                     range=["#2f7d6d", "#c0392b"])),
                        tooltip=FEATURES + ["charges", "prediction"]).properties(height=320), width="stretch")

with tab3:
    st.markdown("Алгоритм один - **градиентный бустинг** (`GradientBoostingRegressor`). Конфигурации отличаются "
                "гиперпараметрами, которые меняют структуру модели: число и глубина деревьев, шаг обучения, "
                "доля выборки на дерево, минимальный размер листа.")
    tab = pd.DataFrame([{"конфигурация": v["title"], **v["params"], "R² train": v["train"]["R2"],
                         "R² test": v["test"]["R2"], "MAE train, $": round(v["train"]["MAE"]),
                         "MAE test, $": round(v["test"]["MAE"]), "MAE CV, $": round(v["cv_mae"])}
                        for v in meta["configs"].values()])
    st.dataframe(tab, hide_index=True, width="stretch")
    cs, cb, cc = (meta["configs"][k] for k in ("simple", "balanced", "complex"))
    st.markdown(f"- **Простая** не видит взаимодействий признаков (например, что курение сильнее бьёт по людям "
                f"с высоким ИМТ), поэтому ошибается в среднем на ${cs['test']['MAE']:,.0f}.\n"
                f"- **Сбалансированная** точнее всех на новых данных: R² {cb['test']['R2']:.3f}, "
                f"ошибка ${cb['test']['MAE']:,.0f}.\n"
                f"- **Сложная** почти идеально запомнила обучающие данные (ошибка ${cc['train']['MAE']:,.0f}), "
                f"но на новых людях ошибается на ${cc['test']['MAE']:,.0f}: это переобучение.")
    d = test.melt(id_vars=["actual", "smoker"], value_vars=list(meta["configs"]), var_name="config",
                  value_name="predicted")
    d["конфигурация"] = d["config"].map({k: v["title"] for k, v in meta["configs"].items()})
    st.markdown("**Прогноз против факта на тестовой выборке** (268 человек, которых модели не видели)")
    st.altair_chart(alt.Chart(d).mark_circle(size=25, opacity=0.6).encode(
        x=alt.X("actual:Q", title="реальные расходы, $"), y=alt.Y("predicted:Q", title="прогноз, $"),
        color=alt.Color("smoker:N", title="курит", scale=alt.Scale(domain=["no", "yes"], range=["#2f7d6d", "#c0392b"])),
        column=alt.Column("конфигурация:N", title=None, sort=list(d["конфигурация"].unique()))
    ).properties(width=230, height=260))
