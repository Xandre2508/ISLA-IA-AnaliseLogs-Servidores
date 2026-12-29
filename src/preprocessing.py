"""Módulo de auditoria, divisão Treino/Teste e pré-processamento sem fuga de dados."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# DE ONDE VÊM: config/settings.py define as colunas de entrada, o alvo (estado_servidor), a % de teste e a seed
from config.settings import (
    CATEGORICAL_FEATURES,
    FEATURE_COLUMNS,
    NUMERIC_FEATURES,
    RANDOM_SEED,
    TARGET_COLUMN,
    TEST_SIZE,
)


def calcular_sha256(file_path: Path) -> str:
    """Calcula a assinatura criptográfica SHA-256 de um ficheiro.

    DE ONDE VEM: `file_path` vem de `DATASET_PATH` (`logs_servidor.csv`) ou `HUMAN_RESOLVED_PATH`.
    PORQUÊ: Prova que o ficheiro não foi corrompido nem alterado antes de treinar a IA.
    """
    digest = hashlib.sha256()
    with file_path.open("rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            digest.update(chunk)
    return digest.hexdigest()


def auditar_dataset(df: pd.DataFrame, source_path: Path | None = None) -> dict[str, Any]:
    """Verifica qualidade, valores nulos, limites físicos e integridade do dataset.

    DE ONDE VEM: `df` é o DataFrame carregado ou gerado por `gerar_dataset_historico()`.
    PORQUÊ: Garante qualidade dos dados antes da modelação (fase Data Understanding do CRISP-DM).
    """
    colunas_em_falta = [c for c in FEATURE_COLUMNS + [TARGET_COLUMN] if c not in df.columns]
    if colunas_em_falta:
        raise ValueError(f"Colunas obrigatórias em falta no dataset: {colunas_em_falta}")

    # Verifica se os sensores físicos estão dentro dos limites plausíveis
    ram_ok = ((df["utilizacao_ram"] >= 0.0) & (df["utilizacao_ram"] <= 100.0)).all()
    cpu_ok = ((df["carga_cpu"] >= 0.0) & (df["carga_cpu"] <= 100.0)).all()
    warn_ok = ((df["freq_warnings_logs"] >= 0) & (df["freq_warnings_logs"] <= 200)).all()
    tempo_ok = (
        ((df["hora_atualizacao"] >= 0) & (df["hora_atualizacao"] <= 23)).all()
        and ((df["dia_semana"] >= 0) & (df["dia_semana"] <= 6)).all()
    )
    alvo_ok = df[TARGET_COLUMN].isin([0, 1]).all()

    dist_classes = df[TARGET_COLUMN].value_counts().sort_index().to_dict()
    return {
        "n_registos": int(len(df)),
        "n_nulos": int(df[FEATURE_COLUMNS + [TARGET_COLUMN]].isna().sum().sum()),
        "n_duplicados_features": int(df.duplicated(subset=FEATURE_COLUMNS).sum()),
        "limites_fisicos_validos": bool(ram_ok and cpu_ok and warn_ok and tempo_ok and alvo_ok),
        "distribuicao_classes": {str(k): int(v) for k, v in dist_classes.items()},
        "proporcao_falhas": round(float(df[TARGET_COLUMN].mean()), 4),
        "codigos_log_distintos": sorted(df["codigo_log"].astype(str).unique().tolist()),
        "ram_min_max": [float(df["utilizacao_ram"].min()), float(df["utilizacao_ram"].max())],
        "cpu_min_max": [float(df["carga_cpu"].min()), float(df["carga_cpu"].max())],
        "warnings_min_max": [int(df["freq_warnings_logs"].min()), int(df["freq_warnings_logs"].max())],
        "sha256": calcular_sha256(source_path) if source_path and source_path.exists() else None,
    }


def carregar_e_dividir_dados(
    csv_path: Path,
    test_size: float = TEST_SIZE,
    seed: int = RANDOM_SEED,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.DataFrame]:
    """Lê o CSV histórico e divide-o em Treino (80%) e Teste Isolado (20%).

    DE ONDE VÊM:
    - `csv_path` vem de `DATASET_PATH` (`logs_servidor.csv`).
    - `test_size` (0.20) e `seed` (42) vêm de `config/settings.py`.
    - `X` fica com as 6 `FEATURE_COLUMNS` e `y` com a coluna alvo `TARGET_COLUMN` (`estado_servidor`).
    """
    # O QUE FAZ: Força `codigo_log` a texto para não ser interpretado como quantidade numérica
    df = pd.read_csv(csv_path, dtype={"codigo_log": str})
    df["codigo_log"] = df["codigo_log"].astype(str)

    X = df[FEATURE_COLUMNS].copy()
    y = df[TARGET_COLUMN].astype(int).copy()

    # PORQUÊ `stratify=y`: Mantém a mesma proporção de falhas (~21.7%) no treino (1200) e no teste (300)
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=seed,
        stratify=y,
    )
    return X_train, X_test, y_train, y_test, df


def criar_preprocessador(scale_numeric: bool = True) -> ColumnTransformer:
    """Constrói o pré-processador de colunas (`ColumnTransformer`) sem fuga de dados.

    DE ONDE VÊM:
    - `NUMERIC_FEATURES` (hora, dia, RAM, CPU, warnings) e `CATEGORICAL_FEATURES` (`codigo_log`) vêm de `config/settings.py`.
    - `scale_numeric` vem de `src/modeling.py` (`True` para Logística/Dummy, `False` para Random Forest).

    PORQUÊ:
    - Aplicado dentro do `Pipeline`, calcula médias/desvios APENAS no fold de treino (zero data leakage).
    - `OneHotEncoder(handle_unknown='ignore')` transforma códigos de erro em binário 0/1 sem inventar
      ordem numérica (ex.: 999 > 100) e evita erros em produção quando aparece um código novo (ex.: 512).
    """
    num_transformer = StandardScaler() if scale_numeric else "passthrough"
    cat_transformer = OneHotEncoder(handle_unknown="ignore", sparse_output=False)

    return ColumnTransformer(
        transformers=[
            ("num", num_transformer, NUMERIC_FEATURES),
            ("cat", cat_transformer, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )
