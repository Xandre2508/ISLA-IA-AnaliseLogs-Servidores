"""Módulo de treino comparativo, afinação GridSearchCV e controlo de overfitting."""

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

# DE ONDE VÊM: `CV_FOLDS` (5) e `RANDOM_SEED` (42) vêm de `config/settings.py`;
# `criar_preprocessador` vem de `src/preprocessing.py`
from config.settings import CV_FOLDS, RANDOM_SEED
from src.preprocessing import criar_preprocessador

# O QUE FAZ: Define o conjunto de métricas calculadas em cada fold da Validação Cruzada
# PORQUÊ: Como o dataset é desbalanceado, avaliamos F1, F2 (peso extra no Recall) e ROC-AUC além de Accuracy
SCORING_METRICS = {
    "accuracy": "accuracy",
    "precision": "precision",
    "recall": "recall",
    "f1": "f1",
    "f2": make_scorer(fbeta_score, beta=2, zero_division=0),
    "roc_auc": "roc_auc",
}


def criar_pipeline_baseline(seed: int = RANDOM_SEED) -> Pipeline:
    """Cria o modelo Baseline (`DummyClassifier`) que prevê respeitando a frequência das classes.

    PORQUÊ: Referencial estatístico mínimo para provar que os outros modelos aprendem acima do acaso.
    """
    return Pipeline(
        steps=[
            ("prep", criar_preprocessador(scale_numeric=True)),
            ("clf", DummyClassifier(strategy="stratified", random_state=seed)),
        ]
    )


def criar_pipeline_regressao_logistica(seed: int = RANDOM_SEED) -> Pipeline:
    """Cria o modelo linear (`LogisticRegression` com penalização L2).

    PORQUÊ: Testa se uma fronteira linear simples é suficiente e dá pesos interpretáveis (Odds Ratios).
    """
    return Pipeline(
        steps=[
            ("prep", criar_preprocessador(scale_numeric=True)),  # Precisa de StandardScaler
            ("clf", LogisticRegression(max_iter=1000, solver="lbfgs", random_state=seed)),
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
    """Cria o modelo principal (`RandomForestClassifier` regularizada).

    PORQUÊ: Ensemble de árvores (Bagging) que capta relações não-lineares (RAM x warnings x hora)
    e prevê em menos de 1ms. `max_depth` e `min_samples_leaf` evitam que as árvores decorem o treino.
    """
    return Pipeline(
        steps=[
            ("prep", criar_preprocessador(scale_numeric=False)),  # Árvores não precisam de escalar números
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
    """Avalia um pipeline em Validação Cruzada (treino vs. validação) e mede o overfitting.

    DE ONDE VÊM: `X_train` e `y_train` vêm de `carregar_e_dividir_dados()` (apenas os 80% de treino).
    O QUE FAZ: Calcula médias/desvios em treino e CV e a diferença `overfitting_gap_f1`.
    """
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
        resumo[f"cv_{metric}_mean"] = float(np.mean(res[f"test_{metric}"]))
        resumo[f"cv_{metric}_std"] = float(np.std(res[f"test_{metric}"]))
        resumo[f"train_{metric}_mean"] = float(np.mean(res[f"train_{metric}"]))
        resumo[f"train_{metric}_std"] = float(np.std(res[f"train_{metric}"]))

    # PORQUÊ: Se `train_f1` for 1.00 e `cv_f1` for baixo, o gap é grande -> sinal de overfitting!
    resumo["overfitting_gap_f1"] = round(resumo["train_f1_mean"] - resumo["cv_f1_mean"], 4)
    resumo["overfitting_gap_acc"] = round(resumo["train_accuracy_mean"] - resumo["cv_accuracy_mean"], 4)
    return resumo


def _afinar_com_grid(
    pipeline: Pipeline,
    param_grid: dict[str, list[Any]],
    X_train: pd.DataFrame,
    y_train: pd.Series,
    cv: StratifiedKFold,
) -> GridSearchCV:
    """Helper reutilizável para testar combinações de hiperparâmetros otimizando F1 em 5-Fold CV."""
    grid = GridSearchCV(
        estimator=pipeline,
        param_grid=param_grid,
        cv=cv,
        scoring=SCORING_METRICS,
        refit="f1",
        return_train_score=True,
        n_jobs=1,
    )
    grid.fit(X_train, y_train)
    return grid


def treinar_e_afinar_modelos(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    seed: int = RANDOM_SEED,
    n_splits: int = CV_FOLDS,
) -> dict[str, Any]:
    """Treina Baseline, afina Regressão Logística e Random Forest em CV e testa controlo de overfit.

    DE ONDE VÊM: `X_train` e `y_train` vêm dos 1200 registos de treino (`src/main.py`).
    PORQUÊ: Os 300 registos de teste nunca entram aqui — toda a escolha de parâmetros acontece em CV.
    """
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)

    # 1. Baseline (DummyClassifier)
    pipe_dummy = criar_pipeline_baseline(seed=seed)
    cv_dummy = avaliar_cv_modelo(pipe_dummy, X_train, y_train, cv)
    pipe_dummy.fit(X_train, y_train)

    # 2. Regressão Logística afinada em 5-Fold CV
    grid_lr = _afinar_com_grid(
        criar_pipeline_regressao_logistica(seed=seed),
        {"clf__C": [0.05, 0.1, 0.5, 1.0, 5.0, 10.0], "clf__class_weight": [None, "balanced"]},
        X_train,
        y_train,
        cv,
    )
    best_lr = grid_lr.best_estimator_
    cv_lr = avaliar_cv_modelo(best_lr, X_train, y_train, cv)

    # 3. Random Forest sem limites (`max_depth=None`, `min_samples_leaf=1`)
    # PORQUÊ: Serve de prova experimental de que sem regularização a árvore decora o treino (gap ~0.19)
    pipe_rf_unconstrained = criar_pipeline_random_forest(
        seed=seed, n_estimators=150, max_depth=None, min_samples_split=2, min_samples_leaf=1, class_weight=None
    )
    cv_rf_unconstrained = avaliar_cv_modelo(pipe_rf_unconstrained, X_train, y_train, cv)
    pipe_rf_unconstrained.fit(X_train, y_train)

    # 4. Random Forest afinada e regularizada em 5-Fold CV (vencedora do projeto)
    grid_rf = _afinar_com_grid(
        criar_pipeline_random_forest(seed=seed),
        {
            "clf__n_estimators": [120],
            "clf__max_depth": [6, 8, 10],
            "clf__min_samples_split": [4, 8],
            "clf__min_samples_leaf": [3, 5],
            "clf__class_weight": [None, "balanced"],
        },
        X_train,
        y_train,
        cv,
    )
    best_rf = grid_rf.best_estimator_
    cv_rf = avaliar_cv_modelo(best_rf, X_train, y_train, cv)

    return {
        "cv": cv,
        "models": {
            "Baseline (Dummy)": pipe_dummy,
            "Regressão Logística": best_lr,
            "Random Forest": best_rf,
        },
        "unconstrained_rf": {"model": pipe_rf_unconstrained, "cv_metrics": cv_rf_unconstrained},
        "cv_results": {
            "Baseline (Dummy)": cv_dummy,
            "Regressão Logística": cv_lr,
            "Random Forest": cv_rf,
        },
        "best_params": {
            "Regressão Logística": grid_lr.best_params_,
            "Random Forest": grid_rf.best_params_,
        },
        "grid_objects": {"Regressão Logística": grid_lr, "Random Forest": grid_rf},
    }
