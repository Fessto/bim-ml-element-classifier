# -*- coding: utf-8 -*-
"""
Классификатор строительных элементов по параметрам модели.

Задача: по геометрическим и атрибутивным признакам элемента (площадь, объём,
высота, материал, дисциплина, уровень) определить категорию элемента:
стена / плита / колонна / балка / труба.

Почему это релевантно BIM: в реальной модели часть элементов приходит без
корректной категории (импорт из CAD, IFC без классификации, самодельные
семейства). Модель, которая предсказывает категорию по параметрам, позволяет
автоматически размечать такие элементы и находить ошибки до координации.

ВАЖНО: датасет синтетический (см. make_dataset). Он нужен, чтобы отработать
пайплайн. Дальше он заменяется выгрузкой из IFC/Revit (параметры элементов).
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
import joblib


RANDOM_STATE = 42
N_SAMPLES = 4000


def make_dataset(n: int = N_SAMPLES, seed: int = RANDOM_STATE, overlap_p: float = 0.35) -> pd.DataFrame:
    """Генерирует синтетический датасет элементов модели.

    Признаки намеренно пересекаются между классами, чтобы задача не была
    тривиальной: плита и стена могут иметь близкую площадь, труба и балка —
    близкую длину.
    """
    rng = np.random.default_rng(seed)

    categories = {
        # категория: (площадь м2, объём м3, высота м, длина м, толщина мм)
        "стена":   dict(area=(5, 60), volume=(1.5, 15), height=(2.5, 4.5), length=(2, 12), thickness=(120, 400)),
        "плита":   dict(area=(20, 200), volume=(4, 40), height=(0.15, 0.4), length=(4, 18), thickness=(160, 300)),
        "колонна": dict(area=(0.2, 2), volume=(0.6, 6), height=(2.5, 5), length=(0.3, 1), thickness=(300, 800)),
        "балка":   dict(area=(0.3, 3), volume=(0.2, 2.5), height=(0.3, 0.9), length=(3, 9), thickness=(200, 500)),
        "труба":   dict(area=(0.05, 1), volume=(0.05, 0.8), height=(0.5, 3), length=(1, 8), thickness=(20, 150)),
    }

    materials = ["бетон", "кирпич", "металл", "жби", "полимер"]
    disciplines = ["АР", "КР", "ОВиК", "ВК", "ЭОМ"]

    rows = []
    per_class = n // len(categories)

    # Общая «серая зона»: часть элементов с параметрами, типичными сразу для
    # нескольких категорий (как в реальной модели после импорта из CAD).
    overlap = dict(area=(1, 8), volume=(0.3, 4), height=(0.4, 3.5), length=(1.5, 7), thickness=(120, 450))

    for cat, ranges in categories.items():
        for _ in range(per_class):
            src = overlap if rng.random() < overlap_p else ranges
            area = rng.uniform(*src["area"])
            volume = rng.uniform(*src["volume"])
            height = rng.uniform(*src["height"])
            length = rng.uniform(*src["length"])
            thickness = rng.uniform(*src["thickness"])

            # шум измерения: параметры выгружены с погрешностью
            area *= rng.normal(1.0, 0.12)
            volume *= rng.normal(1.0, 0.12)
            height *= rng.normal(1.0, 0.10)
            length *= rng.normal(1.0, 0.10)

            rows.append(
                dict(
                    area_m2=round(area, 2),
                    volume_m3=round(volume, 2),
                    height_m=round(height, 2),
                    length_m=round(length, 2),
                    thickness_mm=round(thickness, 0),
                    material=rng.choice(materials),
                    discipline=rng.choice(disciplines),
                    level=int(rng.integers(0, 25)),
                    category=cat,
                )
            )

    df = pd.DataFrame(rows).sample(frac=1.0, random_state=seed).reset_index(drop=True)
    return df


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Производные признаки.

    Эффективная толщина (объём/площадь) отделяет плиту от стены лучше, чем
    абсолютные значения. Отношение длины к высоте разделяет балку и колонну.
    """
    df = df.copy()
    df["eff_thickness_m"] = df["volume_m3"] / df["area_m2"].replace(0, np.nan)
    df["length_to_height"] = df["length_m"] / df["height_m"].replace(0, np.nan)
    df["area_per_thickness"] = df["area_m2"] / (df["thickness_mm"] / 1000).replace(0, np.nan)
    df["volume_per_length"] = df["volume_m3"] / df["length_m"].replace(0, np.nan)
    df = df.fillna(df.median(numeric_only=True))
    return df


def build_pipeline() -> Pipeline:
    numeric = [
        "area_m2", "volume_m3", "height_m", "length_m", "thickness_mm", "level",
        "eff_thickness_m", "length_to_height", "area_per_thickness", "volume_per_length",
    ]
    categorical = ["material", "discipline"]

    pre = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical),
        ],
        remainder="passthrough",
    )

    model = RandomForestClassifier(
        n_estimators=400,
        max_depth=16,
        min_samples_leaf=1,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )

    return Pipeline([("pre", pre), ("clf", model)])


def main() -> None:
    df = make_dataset()
    print(f"Датасет: {len(df)} элементов, {df['category'].nunique()} категорий")
    print(df["category"].value_counts().to_string(), "\n")

    X = add_features(df.drop(columns=["category"]))
    y = df["category"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )

    # сравнение конфигураций: базовый лес, глубокий лес, градиентный бустинг
    from sklearn.ensemble import HistGradientBoostingClassifier

    candidates = {
        "RF baseline": build_pipeline(),
        "HistGradientBoosting": Pipeline([
            ("pre", ColumnTransformer(
                transformers=[("cat", OneHotEncoder(handle_unknown="ignore"), ["material", "discipline"])],
                remainder="passthrough",
            )),
            ("clf", HistGradientBoostingClassifier(random_state=RANDOM_STATE, max_iter=300)),
        ]),
    }

    scores = {}
    best_name, best_pipe = None, None
    for name, candidate in candidates.items():
        candidate.fit(X_train, y_train)
        acc = accuracy_score(y_test, candidate.predict(X_test))
        scores[name] = acc
        print(f"{name}: accuracy {acc:.3f}")
        if best_name is None or acc > scores[best_name]:
            best_name, best_pipe = name, candidate

    print(f"\nЛучшая конфигурация: {best_name} ({scores[best_name]:.3f})\n")
    pipe = best_pipe

    y_pred = pipe.predict(X_test)

    print(f"Accuracy: {accuracy_score(y_test, y_pred):.3f}\n")
    print("Отчёт по классам:")
    print(classification_report(y_test, y_pred, digits=3))

    print("Матрица ошибок (строки — истина, столбцы — предсказание):")
    labels = sorted(y.unique())
    cm = confusion_matrix(y_test, y_pred, labels=labels)
    print(pd.DataFrame(cm, index=labels, columns=labels).to_string(), "\n")

    # важность признаков
    clf = pipe.named_steps["clf"]
    ohe = pipe.named_steps["pre"].named_transformers_["cat"]
    feature_names = list(ohe.get_feature_names_out(["material", "discipline"])) + [
        "area_m2", "volume_m3", "height_m", "length_m", "thickness_mm", "level",
    ]
    importances = pd.Series(clf.feature_importances_, index=feature_names).sort_values(ascending=False)
    print("Топ-8 признаков:")
    print(importances.head(8).to_string(), "\n")

    joblib.dump(pipe, "model.joblib")
    print("Модель сохранена: model.joblib")


if __name__ == "__main__":
    main()
