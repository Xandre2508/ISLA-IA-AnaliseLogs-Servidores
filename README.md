# LogSentinel IA — Análise Contínua de Logs e Previsão de Falhas em Servidores

Projeto desenvolvido no âmbito da unidade curricular de **Inteligência Artificial (3.º Ano — Licenciatura em Engenharia Informática, ISLA Gaia)**.

O sistema combina **Classificação Supervisionada** (Dummy, Regressão Logística e Random Forest regularizada), **Explicabilidade Local/Global (XAI)** e um ciclo **Human-in-the-Loop (HITL)** com proteção anti-poisoning e *Quality Gate* para lidar com códigos de erro inéditos sem interrupção do serviço.

---

## Estrutura Minimalista para Demonstração

```text
ISLA-IA-AnaliseLogs-Servidores/
├── demo.py                             # Demonstração ao vivo passo-a-passo (do Estado 0)
├── config/
│   └── settings.py                     # Hiperparâmetros, limiares CV/HITL e caminhos
├── src/
│   ├── dataset_generator.py            # Geração reprodutível do corpus histórico e stream
│   ├── preprocessing.py                # Auditoria SHA-256, split 80/20 e ColumnTransformer
│   ├── modeling.py                     # 5-Fold GridSearchCV (Baseline, Reg. Logística, RF)
│   ├── evaluation.py                   # Métricas finais, limiar CV (F2), XAI e figuras
│   ├── knowledge_base.py               # Gestão persistente da Base de Conhecimento (JSON)
│   ├── monitor_engine.py               # Motor contínuo LogMonitorAI + auditoria JSONL
│   ├── human_retraining.py             # Retreino HITL, anti-poisoning e Quality Gate
│   └── main.py                         # Pipeline científica completa (N=1500, teste N=300)
├── data/
│   ├── logs_servidor.csv               # Corpus histórico gerado (1 500 registos)
│   ├── knowledge_base.json             # Base de Conhecimento de falhas conhecidas
│   ├── unknown_logs_queue.jsonl        # Fila de eventos desconhecidos/zona cinzenta
│   └── human_resolved_logs.csv         # Histórico auditado de validações humanas
├── outputs/
│   ├── figures/                        # Figuras experimentais (fig1 a fig8)
│   ├── metrics/                        # experiment_summary.json e monitor_audit.jsonl
│   └── models/best_model.joblib        # Modelo Random Forest vencedor persistido
├── tests/
│   └── test_pipeline.py                # Suite pytest (12 testes unitários/integração)
```

---

## Passo-a-Passo: Como Fazer a Demo do 0

### 1. Preparar o ambiente na pasta do projeto

Se estiver num terminal novo em `ISLA-IA-AnaliseLogs-Servidores`:

```powershell
# Caso ainda não exista .venv:
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Se `.venv` já existir, basta ativar:

```powershell
.\.venv\Scripts\Activate.ps1
```

### 2. Executar a pipeline científica completa do 0 (opcional ou para mostrar o treino)

```powershell
python -m src.main
```

Este comando regenera o dataset (`N=1500`), verifica o `SHA-256`, afina os modelos em `5-Fold CV`, avalia no conjunto de teste selado (`N=300`), aplica o limiar ótimo (`0.30`), gera os gráficos em `outputs/figures/` e grava `outputs/models/best_model.joblib`.

Para validar todos os testes automatizados (incluindo proteção *anti-poisoning*):

```powershell
pytest -v
```

### 3. Executar a Demonstração Interativa Ao Vivo (`demo.py`)

```powershell
python demo.py
```

O guião lê um fluxo contínuo de **10 logs em tempo real**, mostrando cada linha e parando automaticamente nos erros:
- **Estado 0:** Repõe `data/knowledge_base.json` apenas para `{204, 307, 409}` e limpa filas pendentes.
- **Logs normais (`100`):** Passam em fluxo contínuo (`[NORMAL] Auditoria registada`).
- **Erro conhecido (`204`, `307`):** Para e mostra o diagnóstico XAI (`+pp no risco`) + os 3 passos enviados ao utilizador final.
- **Erro inédito (`707` ou outro código/métricas escritas em aula):** Para o stream, guarda o log em `data/unknown_logs_queue.jsonl`, envia `[ALERTA ENGENHARIA]` e pede-te ao vivo o **título, causa raiz, severidade e passos** → executa o retreino **HITL + Quality Gate**.
- **Retoma & Reincidência (`707`):** Retoma a leitura dos próximos logs e resolve **automaticamente** a reincidência com a causa raiz e passos que escreveste!

**Atalhos úteis para a apresentação:**
- `python demo.py --auto` — Corre todo o stream e o HITL de seguida sem pausas.
- `python demo.py --csv 15` — Lê e classifica os primeiros 15 logs reais de `data/logs_servidor.csv`.
- `python demo.py --do-zero` — Re-executa todo o treino (`src.main`) de raiz antes do stream.
- `python demo.py --reset` — Limpa filas e repõe a KB ao Estado 0 entre demonstrações.
