import os
import pickle
from datetime import datetime
from typing import Any, Dict, List

import numpy as np
import hashlib
import pandas as pd
from database import postgres_connection
from fastapi import FastAPI
from loguru import logger
from schema import PostGet
from schema import Response

SALT = 'experiment_salt_2026'


def load_sql(query: str, dtypes: Dict[str, Any] = None) -> pd.DataFrame:
    """
    Выполняет SQL-запрос через соединение postgres_connection и возвращает DataFrame.

    Аргументы:
        query: SQL-запрос
        dtypes: словарь типов колонок для pd.read_sql (по умолчанию None)

    Возвращает:
        pd.DataFrame с результатом запроса

    Исключения:
        RuntimeError, если произошла ошибка при выполнении запроса
    """
    conn = postgres_connection()

    try:
        df = pd.read_sql(query, conn, dtype=dtypes)
    except Exception as e:
        raise RuntimeError(f"❌ Ошибка при выполнении SQL-запроса: {e}\nЗапрос: {query}") from e
    finally:
        if hasattr(conn, "close"):
            conn.close()

    return df

def get_exp_group(user_id: int) -> str:
    """
    Определяет группу эксперимента для пользователя на основе его user_id.
    """
    # задаём соль для хеширования, чтобы результаты были стабильными между запусками
    salt = SALT
    user_id_str = f'{user_id}_{salt}'
    encoded_str = hashlib.md5(user_id_str.encode()).hexdigest()
    hash_int = int(encoded_str, 16)

    return 'control' if hash_int % 2 == 0 else 'test'  


def load_model(model_version: str = "default") -> Any:
    """
    Загружает ML-модель из pickle-файла.

    Если код запускается в LMS-окружении (IS_LMS=1),
    директория берётся из переменной окружения MODELS_DIR.
    Иначе используется текущая директория.

    Аргументы:
        model_version: версия модели для загрузки (имя файла без префикса model_ и расширения .pkl)

    Исключения:
        FileNotFoundError — если файл модели не найден.
        RuntimeError — если произошла ошибка при загрузке модели.
    """

    # Определяем директорию с моделями
    if os.environ.get("IS_LMS", "0") == "1":
        models_dir = os.environ.get("MODELS_DIR", ".")
    else:
        models_dir = "."

    # Формируем путь к файлу модели с префиксом model_
    model_filename = f"model_{model_version}.pkl"
    model_path = os.path.join(models_dir, model_filename)

    logger.info(f"Загрузка модели версии '{model_version}' из файла {model_path}...")

    try:
        with open(model_path, "rb") as file:
            model = pickle.load(file)
    except FileNotFoundError:
        raise FileNotFoundError(f"❌ Файл модели версии '{model_version}' не найден: {model_path}")
    except Exception as e:
        raise RuntimeError(f"❌ Ошибка при загрузке модели версии '{model_version}': {e}") from e

    logger.success(f"Модель версии '{model_version}' успешно загружена")

    return model


def load_features(user_table, post_table):
    """Загружаем признаки пользователей и постов из базы данных"""

    logger.info(f"Загрузка признаков из '{user_table}' и '{post_table}'...")

    df_user_features = load_sql(
        f'select * from "{user_table}"')

    logger.info("Загрузка признаков постов...")

    df_post_features = load_sql(
        f'select * from "{post_table}"')

    logger.success(f"Загружено: users={df_user_features.shape}, posts={df_post_features.shape}")

    return df_user_features, df_post_features


def extract_dt_features(dt: datetime) -> pd.DataFrame:
    """формируем временные признаки для тестовой группы"""
    dt_series = pd.Series([dt])
    features = pd.DataFrame(index=dt_series.index)

    features["year"] = dt_series.dt.year.astype("uint16")
    features["month"] = dt_series.dt.month.astype("category")
    features["day"] = dt_series.dt.day.astype("category")
    features["dayofweek"] = (dt_series.dt.dayofweek + 1).astype("category")
    features["is_weekend"] = dt_series.dt.dayofweek.isin([5, 6]).astype("category")
    features["hour"] = dt_series.dt.hour.astype("category")

    # категория времени суток
    part_of_day = pd.Series(
        pd.Categorical(
            [None] * len(dt_series),
            categories=["morning", "afternoon", "evening", "night"],
        ),
        index=dt_series.index,
    )
    part_of_day.loc[(dt_series.dt.hour >= 6) & (dt_series.dt.hour < 12)] = "morning"
    part_of_day.loc[(dt_series.dt.hour >= 12) & (dt_series.dt.hour < 18)] = "afternoon"
    part_of_day.loc[(dt_series.dt.hour >= 18) & (dt_series.dt.hour < 24)] = "evening"
    part_of_day.loc[(dt_series.dt.hour < 6)] = "night"
    features["part_of_day"] = part_of_day.astype("category")

    return features


def extract_control_dt_features(dt: datetime) -> pd.DataFrame:
    """формируем временные признаки для контрольной группы"""
    timestamp = pd.Timestamp(dt)
    return pd.DataFrame(
        [
            {
                "year": timestamp.year,
                "month": timestamp.month,
                "day": timestamp.day,
                "hour": timestamp.hour,
                "day_of_week": timestamp.dayofweek,
                "quarter": timestamp.quarter,
                "week_of_year": int(timestamp.isocalendar().week),
            }
        ]
    )


def calculate_cold_values(df_user_features: pd.DataFrame) -> Dict[str, Any]:
    """
    вычисляет значения признаков для холодного старта, медану для числовых признаков и моду для категориальных
    """
    cold_user_values: Dict[str, Any] = {}
    for col in df_user_features.columns:
        if col == "user_id":
            continue
        series = df_user_features[col]
        if pd.api.types.is_numeric_dtype(series):
            cold_user_values[col] = series.median()
        else:
            mode = series.mode()
            cold_user_values[col] = mode.iloc[0] if not mode.empty else ""

    return cold_user_values

logger.info("Инициализация сервиса...")

app = FastAPI()

#загрузка разных моделей под разные группы эксперимента
#загружаем сразу две модели, чтобы не тратить время на загрузку при каждом запросе

model_control = load_model("control")

model_test = load_model("test")

# загружаем признаки пользователей и постов для обеих групп эксперимента

df_user_control, df_post_control = load_features("danil-bushuev-exx8564_legacy_user_features", "danil-bushuev-exx8564_legacy_post_features")
df_user_test, df_post_test = load_features("danil-bushuev-exx8564_user_features", "danil-bushuev-exx8564_post_features")

df_user_likes = load_sql('select * from "danil-bushuev-exx8564_user_likes" order by user_id')

cold_values_control = calculate_cold_values(df_user_control)
cold_values_test = calculate_cold_values(df_user_test)

logger.success("Сервис успешно инициализирован")

@app.get("/post/recommendations/", response_model=Response)
def recommended_posts(user_id: int, dt: datetime, limit: int = 10) -> Response:
    # определяем группу
    exp_group = get_exp_group(user_id)
    
    # выбираем данные 
    if exp_group == "control":
        model, df_u, df_p, cold_vals = model_control, df_user_control, df_post_control, cold_values_control
    else:
        model, df_u, df_p, cold_vals = model_test, df_user_test, df_post_test, cold_values_test
    
    logger.info(f"Пользователь {user_id} был определен в группу {exp_group}")

    # фильтруем посты, используя df_p
    liked_rows = df_user_likes.loc[df_user_likes["user_id"] == user_id, "liked_posts"]
    liked_posts = set(liked_rows.iloc[0]) if len(liked_rows) else set()

    mask_not_liked = ~df_p["post_id"].isin(liked_posts)
    df_post_candidates = df_p[mask_not_liked]

    if len(df_post_candidates) < limit:
        df_post_candidates = df_p

    # признаки пользователя, используя df_u
    user_rows = df_u[df_u["user_id"] == user_id]
    if user_rows.empty:
        user_rows = pd.DataFrame([{**cold_vals, "user_id": user_id}])

    # формирование df_final
    dt_features = (
        extract_control_dt_features(dt)
        if exp_group == "control"
        else extract_dt_features(dt)
    )
    df_final = pd.merge(
        pd.merge(dt_features, user_rows, how="cross"),
        df_post_candidates,
        how="cross"
    ).drop(columns=["user_id", "post_id", "text"])

    # приведение типов признаков к нужным типам для модели

    if exp_group == "control":
        control_categorical = {"country", "city", "os", "source"}
        for column in model.feature_names_:
            if column in control_categorical:
                df_final[column] = df_final[column].astype(str)
            else:
                df_final[column] = pd.to_numeric(
                    df_final[column], errors="raise"
                )
        df_final = df_final[model.feature_names_]
    else:
        df_final = df_final[model.feature_names_]

    # предсказание и возврат
    like_probs = model.predict_proba(df_final)[:, 1]
    top_N = np.argsort(like_probs)[-limit:][::-1]
    top_posts = df_post_candidates.iloc[top_N]

    # формируем список рекомендаций в виде объектов PostGet
    
    recs = [
        PostGet(id=int(pid), text=str(text), topic=str(topic))
        for pid, text, topic in zip(top_posts["post_id"], top_posts["text"], top_posts["topic"])
    ]

    return Response(exp_group=exp_group, recommendations=recs)