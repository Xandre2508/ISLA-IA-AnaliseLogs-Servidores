"""Configurações globais e constantes do projeto LogSentinel IA."""

from pathlib import Path

# O que faz: Calcula automaticamente a pasta raiz do projeto a partir da localização deste ficheiro
# De onde vem: `__file__` vem do Python (aponta para `config/settings.py`), `.parent.parent` sobe 2 níveis até à raiz
# Porquê: Evita caminhos fixos (ex.: C:\Users\...) e garante que funciona em qualquer computador (Windows/Linux/Mac)
BASE_DIR = Path(__file__).resolve().parent.parent

# O que faz: Define as pastas de dados, saídas, modelos, métricas e figuras
# De onde vem: Todas derivam de `BASE_DIR` definido acima
DATA_DIR = BASE_DIR / "data"
OUTPUTS_DIR = BASE_DIR / "outputs"
MODELS_DIR = OUTPUTS_DIR / "models"
METRICS_DIR = OUTPUTS_DIR / "metrics"
FIGURES_DIR = OUTPUTS_DIR / "figures"

# O que faz: Define os caminhos exatos dos ficheiros principais lidos/gravados pelo sistema
# Porquê: Centraliza tudo aqui — se um ficheiro mudar de nome, só se altera numa linha
DATASET_PATH = DATA_DIR / "logs_servidor.csv"                    # Dataset histórico (1500 registos)
KNOWLEDGE_BASE_PATH = DATA_DIR / "knowledge_base.json"          # Base de Conhecimento com soluções validadas
UNKNOWN_LOGS_PATH = DATA_DIR / "unknown_logs_queue.jsonl"       # Fila de logs desconhecidos para revisão humana
HUMAN_RESOLVED_PATH = DATA_DIR / "human_resolved_logs.csv"      # Histórico dos novos registos validados por humanos
AUDIT_LOG_PATH = OUTPUTS_DIR / "metrics" / "monitor_audit.jsonl"  # Registo de auditoria de todas as decisões (EU AI Act)
BEST_MODEL_PATH = MODELS_DIR / "best_model.joblib"              # Modelo Random Forest vencedor guardado em disco

# Semente fixa para garantir que dados aleatórios, divisão 80/20 e Random Forest dão sempre o mesmo resultado
RANDOM_SEED = 42

# Partição Treino/Teste e Validação Cruzada
TEST_SIZE = 0.20  # 20% dos dados (300 registos) ficam isolados/selados só para o teste final
CV_FOLDS = 5      # Os 80% de treino (1200 registos) são divididos em 5 partes na Validação Cruzada

# Limiares de decisão usados no motor contínuo (Human-in-the-Loop)
# Nota: No `main.py` e na `demo.py` substituímos LIMIAR_DECISAO pelo limiar 0.30 otimizado em CV (F2-Score) para priorizar Recall
LIMIAR_DECISAO = 0.45      # Limiar base acima do qual um erro conhecido dispara solução ao utilizador
ZONA_INCERTEZA_MIN = 0.35  # Limite inferior da zona cinzenta (incerteza da IA)
ZONA_INCERTEZA_MAX = 0.65  # Limite superior da zona cinzenta (acima disto a IA tem alta confiança)

# Definição exata das colunas usadas para treinar a IA
# Porquê (RGPD Art. 5.º): Nomes, emails (`utilizador_final`) e `servidor_id` ficam fora do treino (zero dados pessoais)
NUMERIC_FEATURES = [
    "hora_atualizacao",   # Hora do evento (0 a 23) — deteta janelas noturnas de risco
    "dia_semana",         # Dia da semana (0=Seg a 6=Dom)
    "utilizacao_ram",     # % de memória RAM usada (variável nº 1 no XAI)
    "carga_cpu",          # % de processador em uso
    "freq_warnings_logs", # Quantidade de avisos/warnings nos últimos 15 minutos
]
# Variável categórica nominal (código "204" != 2x código "102", logo não pode ser tratada como número)
CATEGORICAL_FEATURES = ["codigo_log"]
# Lista completa das 6 variáveis de entrada (X) usadas pelo Pipeline scikit-learn
FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES
# Variável alvo (y) a prever: 0 = Operação Normal, 1 = Risco de Falha / Erro
TARGET_COLUMN = "estado_servidor"

# Códigos iniciais previstos no corpus histórico base
INITIAL_LOG_CODES = ["100", "204", "307", "409", "999"]
