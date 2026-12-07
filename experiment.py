# -*- coding: utf-8 -*-
"""Эксперимент: как доля неоднозначных элементов влияет на потолок точности."""
import train as T
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

for p in (0.35, 0.25, 0.15, 0.05):
    df = T.make_dataset(overlap_p=p)
    X = T.add_features(df.drop(columns=["category"]))
    y = df["category"]
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    pipe = T.build_pipeline().fit(Xtr, ytr)
    print(f"overlap={p:.2f}  accuracy={accuracy_score(yte, pipe.predict(Xte)):.3f}")
