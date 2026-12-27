"""Módulo de modelação supervisionada, afinação de hiperparâmetros e controlo de sobreajustamento.

Compara rigorosamente:
1. Baseline (DummyClassifier estratificado)
2. Regressão Logística (modelo linear paramétrico afinado com GridSearchCV)
3. Random Forest (ensemble não-linear afinado com GridSearchCV e regularização estrutural)

Inclui também a comparação explícita entre Random Forest sem restrições (propensa a
sobreajustamento) e Random Forest afinada/regularizada, avaliando o desvio entre
treino e validação cruzada.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import fbeta_score, make_scorer
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline

from config.settings import CV_FOLDS, RANDOM_SEED
from src.preprocessing import criar_preprocessador


SCORING_METRICS = {
    "accuracy": "accuracy",
    "precision": "precision",
    "recall": "recall",
    "f1": "f1",
    "f2": make_scorer(fbeta_score, beta=2, zero_division=0),
    "roc_auc": "roc_auc",
}


def criar_pipeline_baseline(seed: int = RANDOM_SEED) -> Pipeline:
    """Cria a baseline estatística sem aprendizagem real (DummyClassifier)."""
    # PORQUÊ: Referencial mínimo de controlo; qualquer modelo real tem de superar largamente esta baseline
    return Pipeline(
        steps=[
            ("prep", criar_preprocessador(scale_numeric=True)),
            ("clf", DummyClassifier(strategy="stratified", random_state=seed)),
        ]
    )


def criar_pipeline_regressao_logistica(seed: int = RANDOM_SEED) -> Pipeline:
    """Cria o pipeline base de Regressão Logística."""
    # PORQUÊ: Modelo linear (com penalização L2) rápido e interpretável por odds ratios; testa se uma fronteira linear chega
    return Pipeline(
        steps=[
            ("prep", criar_preprocessador(scale_numeric=True)),
            (
                "clf",
                LogisticRegression(
                    max_iter=1000,
                    solver="lbfgs",
                    random_state=seed,
                ),
            ),
        ]
    )


def criar_pipeline_random_forest(
    seed: int = RANDOM_SEED,
    n_estimators: int = 150,
    max_depth: int | None = 7,
    min_samples_split: int = 6,
    min_samples_leaf: int = 4,
    class_weight: str | None = "balanced",
) -> Pipeline:
    """Cria o pipeline base de Random Forest (árvores não requerem escalonamento)."""
    # PORQUÊ: Ensemble Bagging de árvores que capta interações não-lineares (RAM x CPU x Warnings) com inferência <1ms
    # max_depth e min_samples_leaf servem de "travão" (regularização) contra memorização do ruído (overfitting)
    return Pipeline(
        steps=[
            ("prep", criar_preprocessador(scale_numeric=False)),
            (
                "clf",
                RandomForestClassifier(
                    n_estimators=n_estimators,
                    max_depth=max_depth,
                    min_samples_split=min_samples_split,
                    min_samples_leaf=min_samples_leaf,
                    class_weight=class_weight,
                    random_state=seed,
                    n_jobs=1,
                ),
            ),
        ]
    )


def avaliar_cv_modelo(
    pipeline: Pipeline,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    cv: StratifiedKFold,
) -> dict[str, Any]:
    """Executa validação cruzada estratificada devolvendo médias e desvios-padrão (treino e CV)."""
    res = cross_validate(
        pipeline,
        X_train,
        y_train,
        cv=cv,
        scoring=SCORING_METRICS,
        return_train_score=True,
        n_jobs=1,
    )
    resumo: dict[str, Any] = {}
    for metric in SCORING_METRICS:
        test_vals = res[f"test_{metric}"]
        train_vals = res[f"train_{metric}"]
        resumo[f"cv_{metric}_mean"] = float(np.mean(test_vals))
        resumo[f"cv_{metric}_std"] = float(np.std(test_vals))
        resumo[f"train_{metric}_mean"] = float(np.mean(train_vals))
        resumo[f"train_{metric}_std"] = float(np.std(train_vals))
    resumo["overfitting_gap_f1"] = round(
        resumo["train_f1_mean"] - resumo["cv_f1_mean"], 4
    )
    resumo["overfitting_gap_acc"] = round(
        resumo["train_accuracy_mean"] - resumo["cv_accuracy_mean"], 4
    )
    return resumo


def treinar_e_afinar_modelos(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    seed: int = RANDOM_SEED,
    n_splits: int = CV_FOLDS,
) -> dict[str, Any]:
    """Treina Baseline, afina Regressão Logística e Random Forest via GridSearchCV (F1-Score),
    e audita o controlo de sobreajustamento face a uma Random Forest sem restrições.
    """
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)

    # 1. Baseline (DummyClassifier)
    pipe_dummy = criar_pipeline_baseline(seed=seed)
    cv_dummy = avaliar_cv_modelo(pipe_dummy, X_train, y_train, cv)
    pipe_dummy.fit(X_train, y_train)

    # 2. Regressão Logística com GridSearchCV (priorizando F2-Score / Recall)
    pipe_lr = criar_pipeline_regressao_logistica(seed=seed)
    param_grid_lr = {
        "clf__C": [0.05, 0.1, 0.5, 1.0, 5.0, 10.0],
        "clf__class_weight": [None, "balanced"],
    }
    grid_lr = GridSearchCV(
        estimator=pipe_lr,
        param_grid=param_grid_lr,
        cv=cv,
        scoring=SCORING_METRICS,
        refit="f1",
        return_train_score=True,
        n_jobs=1,
    )
    grid_lr.fit(X_train, y_train)
    best_lr = grid_lr.best_estimator_
    cv_lr = avaliar_cv_modelo(best_lr, X_train, y_train, cv)

    # 3. Random Forest sem restrições (referência de sobreajustamento)
    # PORQUÊ: Mostra o que acontece sem regularização — F1 de treino sobe a 1.00, mas o gap em CV dispara (~0.19)
    pipe_rf_unconstrained = criar_pipeline_random_forest(
        seed=seed,
        n_estimators=150,
        max_depth=None,
        min_samples_split=2,
        min_samples_leaf=1,
        class_weight=None,
    )
    cv_rf_unconstrained = avaliar_cv_modelo(pipe_rf_unconstrained, X_train, y_train, cv)
    pipe_rf_unconstrained.fit(X_train, y_train)

    # 4. Random Forest afinada e regularizada com GridSearchCV (F1-Score equilibrado)
    # O QUE FAZ: Testa combinações de profundidade/folhas apenas em 5-Fold CV (sem tocar nos 20% de teste)
    pipe_rf = criar_pipeline_random_forest(seed=seed)
    param_grid_rf = {
        "clf__n_estimators": [120],
        "clf__max_depth": [6, 8, 10],
        "clf__min_samples_split": [4, 8],
        "clf__min_samples_leaf": [3, 5],
        "clf__class_weight": [None, "balanced"],
    }
    grid_rf = GridSearchCV(
        estimator=pipe_rf,
        param_grid=param_grid_rf,
        cv=cv,
        scoring=SCORING_METRICS,
        refit="f1",
        return_train_score=True,
        n_jobs=1,
    )
    grid_rf.fit(X_train, y_train)
    best_rf = grid_rf.best_estimator_
    cv_rf = avaliar_cv_modelo(best_rf, X_train, y_train, cv)

    return {
        "cv": cv,
        "models": {
            "Baseline (Dummy)": pipe_dummy,
            "Regressão Logística": best_lr,
            "Random Forest": best_rf,
        },
        "unconstrained_rf": {
            "model": pipe_rf_unconstrained,
            "cv_metrics": cv_rf_unconstrained,
        },
        "cv_results": {
            "Baseline (Dummy)": cv_dummy,
            "Regressão Logística": cv_lr,
            "Random Forest": cv_rf,
        },
        "best_params": {
            "Regressão Logística": grid_lr.best_params_,
            "Random Forest": grid_rf.best_params_,
        },
        "grid_objects": {
            "Regressão Logística": grid_lr,
            "Random Forest": grid_rf,
        },
    }
