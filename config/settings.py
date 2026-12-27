"""Configurações globais e constantes do projeto LogSentinel IA."""

from pathlib import Path

# Diretório raiz do repositório
BASE_DIR = Path(__file__).resolve().parent.parent

# Diretórios de dados e artefactos
DATA_DIR = BASE_DIR / "data"
OUTPUTS_DIR = BASE_DIR / "outputs"
MODELS_DIR = OUTPUTS_DIR / "models"
METRICS_DIR = OUTPUTS_DIR / "metrics"
FIGURES_DIR = OUTPUTS_DIR / "figures"

# Ficheiros principais
DATASET_PATH = DATA_DIR / "logs_servidor.csv"
KNOWLEDGE_BASE_PATH = DATA_DIR / "knowledge_base.json"
UNKNOWN_LOGS_PATH = DATA_DIR / "unknown_logs_queue.jsonl"
HUMAN_RESOLVED_PATH = DATA_DIR / "human_resolved_logs.csv"
AUDIT_LOG_PATH = OUTPUTS_DIR / "metrics" / "monitor_audit.jsonl"
BEST_MODEL_PATH = MODELS_DIR / "best_model.joblib"

# Semente fixa para garantir que dados, splits e Random Forest dão sempre o mesmo resultado (reprodutibilidade)
RANDOM_SEED = 42

# Partição e validação cruzada (80% Treino / 20% Teste selado + 5 folds apenas no treino)
TEST_SIZE = 0.20
CV_FOLDS = 5

# Limiares de decisão do motor contínuo (Human-in-the-Loop)
# Abaixo de INCERTEZA_MIN e código de rotina -> Normal
# Entre INCERTEZA_MIN e ZONA_INCERTEZA_MAX -> Zona cinzenta -> Escalamento Humano
# Acima de LIMIAR_DECISAO -> Falha provável; se código conhecido -> notifica user final
# NOTA: Em produção/demo usamos o limiar 0.30 afinado exclusivamente em CV (F2-Score) para priorizar Recall
LIMIAR_DECISAO = 0.45
ZONA_INCERTEZA_MIN = 0.35
ZONA_INCERTEZA_MAX = 0.65

# Definição das colunas do modelo supervisionado
# PORQUÊ RGPD: Nomes, emails e IDs de utilizador ficam propositadamente de fora das features de treino!
NUMERIC_FEATURES = [
    "hora_atualizacao",
    "dia_semana",
    "utilizacao_ram",
    "carga_cpu",
    "freq_warnings_logs",
]
# codigo_log é categórica nominal (ex.: "204", "707") e não um número contínuo
CATEGORICAL_FEATURES = ["codigo_log"]
FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES
TARGET_COLUMN = "estado_servidor"

# Códigos de log iniciais conhecidos no catálogo histórico
INITIAL_LOG_CODES = ["100", "204", "307", "409", "999"]
