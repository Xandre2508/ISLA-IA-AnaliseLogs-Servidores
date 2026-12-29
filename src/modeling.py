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

# De onde vêm: `CV_FOLDS` (5) e `RANDOM_SEED` (42) vêm de `config/settings.py`;
# `criar_preprocessador` vem de `src/preprocessing.py`
from config.settings import CV_FOLDS, RANDOM_SEED
from src.preprocessing import criar_preprocessador

# O que faz: Define as 6 métricas calculadas em todos os folds durante a Validação Cruzada
# Porquê: Em dados desbalanceados avaliamos F1, F2 (prioriza apanhar falhas) e ROC-AUC além da Accuracy
SCORING_METRICS = {
    "accuracy": "accuracy",
    "precision": "precision",
    "recall": "recall",
    "f1": "f1",
    "f2": make_scorer(fbeta_score, beta=2, zero_division=0),  # Dá 4x mais peso ao Recall que à Precision
    "roc_auc": "roc_auc",
}


def criar_pipeline_baseline(seed: int = RANDOM_SEED) -> Pipeline:
    """Cria o modelo Baseline (`DummyClassifier`) que prevê ao acaso respeitando proporções."""
    # Porquê: Ponto de controlo obrigatório — qualquer modelo de IA tem de vencer claramente esta baseline
    return Pipeline(
        steps=[
            ("prep", criar_preprocessador(scale_numeric=True)),
            ("clf", DummyClassifier(strategy="stratified", random_state=seed)),
        ]
    )


def criar_pipeline_regressao_logistica(seed: int = RANDOM_SEED) -> Pipeline:
    """Cria o modelo linear (`LogisticRegression` com regularização L2)."""
    # Porquê: Modelo linear simples e interpretável (Odds Ratios); serve para testar até onde uma reta chega
    return Pipeline(
        steps=[
            ("prep", criar_preprocessador(scale_numeric=True)),  # Logística precisa de StandardScaler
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
    """Cria o modelo principal (`RandomForestClassifier` regularizada)."""
    # De onde vêm os parâmetros: valores base são testados/substituídos pelo GridSearchCV mais abaixo
    # Porquê: Junta várias árvores (Bagging) para captar relações não-lineares com inferência <1ms
    # `max_depth` e `min_samples_leaf` funcionam como travões contra overfitting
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
                    n_jobs=1,  # Execução determinística em 1 núcleo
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
    """Executa 5-Fold Cross-Validation e mede o desvio Treino vs. Validação (overfitting gap)."""
    # De onde vêm: `pipeline` (modelo a testar), `X_train`/`y_train` (1200 registos de treino) e `cv` (5 folds)
    # O que faz: Treina 5 vezes em 4/5 dos dados e valida na 5.ª parte, guardando também a nota no treino
    res = cross_validate(
        pipeline,
        X_train,
        y_train,
        cv=cv,
        scoring=SCORING_METRICS,
        return_train_score=True,  # Permite comparar nota de treino vs nota de validação
        n_jobs=1,
    )
    resumo: dict[str, Any] = {}
    for metric in SCORING_METRICS:
        # Calcula média e desvio-padrão dos 5 folds para cada métrica
        resumo[f"cv_{metric}_mean"] = float(np.mean(res[f"test_{metric}"]))
        resumo[f"cv_{metric}_std"] = float(np.std(res[f"test_{metric}"]))
        resumo[f"train_{metric}_mean"] = float(np.mean(res[f"train_{metric}"]))
        resumo[f"train_{metric}_std"] = float(np.std(res[f"train_{metric}"]))

    # O que faz: Calcula quanto o modelo caiu do treino para a validação (`overfitting_gap_f1`)
    # Porquê: Um gap grande (ex.: 0.19) prova memorização (overfitting); um gap pequeno (~0.05) prova generalização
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
    """Helper que testa todas as combinações de hiperparâmetros e escolhe a melhor por F1 em CV."""
    # Porquê `refit="f1"`: Depois de testar todas as combinações, re-treina a vencedora em todo o `X_train`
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
    """Treina os 3 modelos em 5-Fold CV sobre o treino (1200) sem tocar nos 300 logs de teste."""
    # De onde vêm: `X_train`, `y_train` vêm do `carregar_e_dividir_dados()` em `src/main.py`
    # O que faz: Cria divisor estratificado de 5 folds com baralhamento fixo (`seed=42`)
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)

    # 1. Baseline (DummyClassifier) -> avalia em CV e ajusta no treino completo
    pipe_dummy = criar_pipeline_baseline(seed=seed)
    cv_dummy = avaliar_cv_modelo(pipe_dummy, X_train, y_train, cv)
    pipe_dummy.fit(X_train, y_train)

    # 2. Regressão Logística -> afina parâmetro `C` (força da regularização) e pesos de classe em CV
    grid_lr = _afinar_com_grid(
        criar_pipeline_regressao_logistica(seed=seed),
        {"clf__C": [0.05, 0.1, 0.5, 1.0, 5.0, 10.0], "clf__class_weight": [None, "balanced"]},
        X_train,
        y_train,
        cv,
    )
    best_lr = grid_lr.best_estimator_  # Melhor pipeline de Regressão Logística encontrado (C=5.0)
    cv_lr = avaliar_cv_modelo(best_lr, X_train, y_train, cv)

    # 3. Random Forest sem restrições (`max_depth=None`, `min_samples_leaf=1`)
    # Porquê: Serve apenas para provar ao professor que sem travões a árvore decora o treino (gap = 0.1921)
    pipe_rf_unconstrained = criar_pipeline_random_forest(
        seed=seed, n_estimators=150, max_depth=None, min_samples_split=2, min_samples_leaf=1, class_weight=None
    )
    cv_rf_unconstrained = avaliar_cv_modelo(pipe_rf_unconstrained, X_train, y_train, cv)
    pipe_rf_unconstrained.fit(X_train, y_train)

    # 4. Random Forest afinada e regularizada (vencedora: depth=8, leaf=3, n=120 -> gap cai ~70% para 0.0584)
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

    # Devolve dicionário completo para `src/main.py` usar na avaliação final, XAI e motor contínuo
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
