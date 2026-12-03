from pathlib import Path
import pickle

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st


PROJECT_DIR = Path(__file__).resolve().parent
MODEL_PATH = PROJECT_DIR / "hw1_model.pickle"
TRAIN_PATH = PROJECT_DIR / "cars_train.csv"
UNIT_COLUMNS = ("mileage", "engine", "max_power")
NUMERIC_COLUMNS = ("year", "km_driven", "seats")


@st.cache_resource
def load_model():
    with MODEL_PATH.open("rb") as file:
        return pickle.load(file)


@st.cache_data
def load_eda_data():
    data = pd.read_csv(TRAIN_PATH, usecols=["selling_price", "max_power"])
    data["max_power"] = without_units(data["max_power"])
    return data


def without_units(values):
    numbers = values.astype("string").str.split().str[0]
    return pd.to_numeric(numbers, errors="coerce").astype(float)


def prepare_features(data, feature_names):
    missing = [name for name in feature_names if name not in data.columns]
    if missing:
        raise ValueError(f"В CSV не хватает столбцов: {', '.join(missing)}.")
    if data.empty:
        raise ValueError("Добавь в CSV хотя бы одну строку с данными.")

    features = data.loc[:, feature_names].copy()
    for name in UNIT_COLUMNS:
        features[name] = without_units(features[name])
    for name in NUMERIC_COLUMNS:
        features[name] = pd.to_numeric(features[name], errors="coerce").astype(float)
    return features


def show_eda():
    try:
        data = load_eda_data()
    except FileNotFoundError:
        st.info("Для графиков положи cars_train.csv рядом с app.py.")
        return
    except (ValueError, UnicodeDecodeError):
        st.error("В cars_train.csv должны быть столбцы selling_price и max_power.")
        return

    left, right = st.columns(2)
    figure, axis = plt.subplots(figsize=(6, 4), layout="constrained")
    axis.hist(data["selling_price"].dropna(), bins=30, color="#286B91")
    axis.set(title="Распределение цен", xlabel="Цена", ylabel="Число машин")
    left.pyplot(figure)
    plt.close(figure)

    valid = data.dropna()
    figure, axis = plt.subplots(figsize=(6, 4), layout="constrained")
    axis.scatter(valid["max_power"], valid["selling_price"], s=9, alpha=0.25, color="#286B91")
    axis.set(title="Мощность и цена", xlabel="Мощность двигателя, bhp", ylabel="Цена")
    right.pyplot(figure)
    plt.close(figure)


def show_predictions(model):
    feature_names = list(model.feature_names_in_)
    with st.expander("Какие столбцы нужны в CSV"):
        st.code(",".join(feature_names), language="text")
    uploaded_file = st.file_uploader("Загрузи CSV с характеристиками машин", type="csv")
    if uploaded_file is None:
        return

    try:
        data = pd.read_csv(uploaded_file)
    except (pd.errors.EmptyDataError, pd.errors.ParserError, UnicodeDecodeError):
        st.error("Не удалось прочитать файл. Сохрани его как CSV с запятыми в кодировке UTF-8.")
        return

    try:
        features = prepare_features(data, feature_names)
        predictions = model.predict(features)
    except ValueError as error:
        st.error(str(error))
        return

    results = data.assign(predicted_price=predictions.round(2))
    st.dataframe(results, hide_index=True)


def show_weights(model):
    feature_names = model.named_steps["preprocess"].get_feature_names_out()
    feature_names = [name.split("__", 1)[-1] for name in feature_names]
    weights = pd.Series(model.named_steps["model"].coef_, index=feature_names)
    weights = weights.sort_values(key=abs)

    figure, axis = plt.subplots(figsize=(9, 8), layout="constrained")
    colors = ["#286B91" if weight >= 0 else "#BB563C" for weight in weights]
    axis.barh(weights.index, weights, color=colors)
    axis.axvline(0, color="#344054", linewidth=0.8)
    axis.set(xlabel="Коэффициент Ridge после стандартизации")
    st.pyplot(figure)
    plt.close(figure)


def main():
    st.set_page_config(page_title="Прогноз цены автомобиля", layout="wide")
    st.title("Прогноз цены автомобиля")

    try:
        model = load_model()
    except FileNotFoundError:
        st.error("Положи hw1_model.pickle рядом с app.py.")
        return

    prediction_tab, eda_tab, weights_tab = st.tabs(["Прогноз", "Анализ данных", "Веса модели"])
    with prediction_tab:
        show_predictions(model)
    with eda_tab:
        show_eda()
    with weights_tab:
        show_weights(model)


if __name__ == "__main__":
    main()
