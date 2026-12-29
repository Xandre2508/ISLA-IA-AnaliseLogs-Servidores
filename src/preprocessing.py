"""Módulo de auditoria, divisão Treino/Teste e pré-processamento sem fuga de dados."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# De onde vêm: `config/settings.py` centraliza colunas, seed=42 e TEST_SIZE=0.20
from config.settings import (
    CATEGORICAL_FEATURES,
    FEATURE_COLUMNS,
    NUMERIC_FEATURES,
    RANDOM_SEED,
    TARGET_COLUMN,
    TEST_SIZE,
)


def calcular_sha256(file_path: Path) -> str:
    """Calcula a assinatura criptográfica SHA-256 de um ficheiro."""
    # O que faz: Cria um objeto de hash SHA-256 vazio e lê o ficheiro aos blocos de 8 KB
    # De onde vem: `file_path` vem de `DATASET_PATH` (logs_servidor.csv) ou `HUMAN_RESOLVED_PATH`
    # Porquê: Prova integridade — se 1 byte mudar no CSV, o hash muda completamente (segurança anti-adulteração)
    digest = hashlib.sha256()
    with file_path.open("rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            digest.update(chunk)
    return digest.hexdigest()


def auditar_dataset(df: pd.DataFrame, source_path: Path | None = None) -> dict[str, Any]:
    """Verifica qualidade, valores nulos, limites físicos e integridade do dataset."""
    # O que faz: Confirma se todas as 6 features + coluna alvo existem no DataFrame `df`
    # De onde vem: `df` vem de `gerar_dataset_historico()` (em `main.py`) ou dos testes pytest
    colunas_em_falta = [c for c in FEATURE_COLUMNS + [TARGET_COLUMN] if c not in df.columns]
    if colunas_em_falta:
        raise ValueError(f"Colunas obrigatórias em falta no dataset: {colunas_em_falta}")

    # Verifica limites físicos válidos para impedir ruído impossível ou dados corrompidos
    ram_ok = ((df["utilizacao_ram"] >= 0.0) & (df["utilizacao_ram"] <= 100.0)).all()
    cpu_ok = ((df["carga_cpu"] >= 0.0) & (df["carga_cpu"] <= 100.0)).all()
    warn_ok = ((df["freq_warnings_logs"] >= 0) & (df["freq_warnings_logs"] <= 200)).all()
    tempo_ok = (
        ((df["hora_atualizacao"] >= 0) & (df["hora_atualizacao"] <= 23)).all()
        and ((df["dia_semana"] >= 0) & (df["dia_semana"] <= 6)).all()
    )
    alvo_ok = df[TARGET_COLUMN].isin([0, 1]).all()

    # Conta quantos eventos existem na classe 0 (Normal) e na classe 1 (Falha)
    dist_classes = df[TARGET_COLUMN].value_counts().sort_index().to_dict()
    return {
        "n_registos": int(len(df)),
        "n_nulos": int(df[FEATURE_COLUMNS + [TARGET_COLUMN]].isna().sum().sum()),
        "n_duplicados_features": int(df.duplicated(subset=FEATURE_COLUMNS).sum()),
        "limites_fisicos_validos": bool(ram_ok and cpu_ok and warn_ok and tempo_ok and alvo_ok),
        "distribuicao_classes": {str(k): int(v) for k, v in dist_classes.items()},
        "proporcao_falhas": round(float(df[TARGET_COLUMN].mean()), 4),  # ~0.2173 (21.73% falhas)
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
    """Lê o CSV histórico e divide-o em Treino (80%) e Teste Isolado (20%)."""
    # O que faz: Carrega o CSV garantindo que `codigo_log` é lido como string (ex.: "204", não número 204)
    # De onde vem: `csv_path` vem de `DATASET_PATH`; `test_size` (0.20) e `seed` (42) vêm de `config/settings.py`
    df = pd.read_csv(csv_path, dtype={"codigo_log": str})
    df["codigo_log"] = df["codigo_log"].astype(str)

    # Separa variáveis de entrada (`X` = 6 colunas) da resposta real (`y` = estado_servidor 0/1)
    X = df[FEATURE_COLUMNS].copy()
    y = df[TARGET_COLUMN].astype(int).copy()

    # O que faz: Divide em 1200 registos de treino (`X_train`, `y_train`) e 300 de teste (`X_test`, `y_test`)
    # Porquê `stratify=y`: Garante exatamente a mesma % de falhas (~21.7%) tanto no treino como no teste
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=seed,
        stratify=y,
    )
    return X_train, X_test, y_train, y_test, df


def criar_preprocessador(scale_numeric: bool = True) -> ColumnTransformer:
    """Constrói o pré-processador de colunas (`ColumnTransformer`) sem fuga de dados."""
    # O que faz: Escala números para média=0 e desvio=1 (`StandardScaler`) se o modelo precisar (Logística)
    # De onde vem: `scale_numeric` é passado por `src/modeling.py` (`True` na Logística, `False` na Random Forest)
    # Porquê: Árvores de decisão não dependem da escala numérica, ao contrário da Regressão Logística
    num_transformer = StandardScaler() if scale_numeric else "passthrough"

    # O que faz: Converte `codigo_log` (texto) em colunas binárias 0/1 (One-Hot Encoding)
    # Porquê `handle_unknown="ignore"`: Impede erro fatal quando surge um código nunca visto em produção (ex.: 512 ou 707)
    cat_transformer = OneHotEncoder(handle_unknown="ignore", sparse_output=False)

    # O que faz: Junta os dois tratamentos num único objeto que corre DENTRO do Pipeline de cada fold
    # Porquê: Evita data leakage (médias e categorias nunca veem os dados de validação nem os de teste)
    return ColumnTransformer(
        transformers=[
            ("num", num_transformer, NUMERIC_FEATURES),
            ("cat", cat_transformer, CATEGORICAL_FEATURES),
        ],
        remainder="drop",  # Ignora qualquer coluna extra (ex.: nome, email, evento_id)
    )
