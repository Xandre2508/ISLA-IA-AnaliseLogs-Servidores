"""Módulo de auditoria, preparação de dados e construção de pipelines sem fuga de informação.

Responsabilidades:
- Validação de integridade, valores nulos, tipos, intervalos e hash SHA-256 (segurança).
- Divisão estratificada Treino/Teste (80%/20%) preservando a proporção de falhas.
- Construção de `ColumnTransformer` com `StandardScaler` para atributos numéricos
  e `OneHotEncoder(handle_unknown="ignore")` para `codigo_log`, permitindo ao
  sistema lidar com códigos de erro inéditos em produção sem falhar.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from config.settings import (
    CATEGORICAL_FEATURES,
    FEATURE_COLUMNS,
    NUMERIC_FEATURES,
    RANDOM_SEED,
    TARGET_COLUMN,
    TEST_SIZE,
)


def calcular_sha256(file_path: Path) -> str:
    """Calcula a assinatura criptográfica SHA-256 de um ficheiro de dados."""
    # PORQUÊ: Garante que o ficheiro não foi corrompido nem adulterado antes de treinar a IA
    digest = hashlib.sha256()
    with file_path.open("rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            digest.update(chunk)
    return digest.hexdigest()


def auditar_dataset(df: pd.DataFrame, source_path: Path | None = None) -> dict[str, Any]:
    """Executa uma auditoria de qualidade e governança ao dataset de logs."""
    missing_cols = [c for c in FEATURE_COLUMNS + [TARGET_COLUMN] if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Colunas obrigatórias em falta no dataset: {missing_cols}")

    n_registos = int(len(df))
    n_nulos = int(df[FEATURE_COLUMNS + [TARGET_COLUMN]].isna().sum().sum())
    n_duplicados_features = int(df.duplicated(subset=FEATURE_COLUMNS).sum())

    dist_classes = df[TARGET_COLUMN].value_counts().sort_index().to_dict()
    proporcao_falhas = float(df[TARGET_COLUMN].mean())
    # Valida sanidade física (ex.: RAM/CPU entre 0-100%, horas 0-23) antes de aceitar os dados
    limites_validos = bool(
        ((df["utilizacao_ram"] >= 0.0) & (df["utilizacao_ram"] <= 100.0)).all()
        and ((df["carga_cpu"] >= 0.0) & (df["carga_cpu"] <= 100.0)).all()
        and ((df["freq_warnings_logs"] >= 0) & (df["freq_warnings_logs"] <= 200)).all()
        and ((df["hora_atualizacao"] >= 0) & (df["hora_atualizacao"] <= 23)).all()
        and ((df["dia_semana"] >= 0) & (df["dia_semana"] <= 6)).all()
        and df[TARGET_COLUMN].isin([0, 1]).all()
    )

    estatisticas = {
        "n_registos": n_registos,
        "n_nulos": n_nulos,
        "n_duplicados_features": n_duplicados_features,
        "limites_fisicos_validos": limites_validos,
        "distribuicao_classes": {str(k): int(v) for k, v in dist_classes.items()},
        "proporcao_falhas": round(proporcao_falhas, 4),
        "codigos_log_distintos": sorted(df["codigo_log"].astype(str).unique().tolist()),
        "ram_min_max": [
            float(df["utilizacao_ram"].min()),
            float(df["utilizacao_ram"].max()),
        ],
        "cpu_min_max": [
            float(df["carga_cpu"].min()),
            float(df["carga_cpu"].max()),
        ],
        "warnings_min_max": [
            int(df["freq_warnings_logs"].min()),
            int(df["freq_warnings_logs"].max()),
        ],
        "sha256": calcular_sha256(source_path) if source_path and source_path.exists() else None,
    }
    return estatisticas


def carregar_e_dividir_dados(
    csv_path: Path,
    test_size: float = TEST_SIZE,
    seed: int = RANDOM_SEED,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.DataFrame]:
    """Carrega o CSV, normaliza tipos e efetua divisão estratificada 80/20."""
    # O QUE FAZ: Lê `codigo_log` como texto (categoria) e não como inteiro numérico
    df = pd.read_csv(csv_path, dtype={"codigo_log": str})
    df["codigo_log"] = df["codigo_log"].astype(str)

    X = df[FEATURE_COLUMNS].copy()
    y = df[TARGET_COLUMN].astype(int).copy()

    # PORQUÊ stratify=y: Como só ~21.7% são falhas (classes desbalanceadas), garante a mesma proporção nos 1200 treino e 300 teste
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=seed,
        stratify=y,
    )
    return X_train, X_test, y_train, y_test, df


def criar_preprocessador(scale_numeric: bool = True) -> ColumnTransformer:
    """Cria o ColumnTransformer hermético (sem data leakage).

    - Variáveis numéricas: StandardScaler (quando `scale_numeric=True`) ou passthrough.
    - Variável categórica `codigo_log`: OneHotEncoder(handle_unknown="ignore")
      para codificar corretamente os códigos de erro sem assumir ordem numérica
      e permitir lidar com códigos inéditos durante monitorização contínua.
    """
    # PORQUÊ ColumnTransformer: Ajusta médias/desvios APENAS em cada fold de treino dentro do Pipeline (zero fuga de dados)
    # Regressão Logística precisa de StandardScaler; Random Forest não precisa (passthrough)
    num_transformer = StandardScaler() if scale_numeric else "passthrough"
    # PORQUÊ handle_unknown="ignore": Impede erro fatal em produção quando aparece um código nunca visto (ex.: 512 ou 707)
    cat_transformer = OneHotEncoder(handle_unknown="ignore", sparse_output=False)

    return ColumnTransformer(
        transformers=[
            ("num", num_transformer, NUMERIC_FEATURES),
            ("cat", cat_transformer, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )
