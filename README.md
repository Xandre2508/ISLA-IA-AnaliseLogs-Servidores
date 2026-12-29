# LogSentinel IA — Análise Contínua de Logs e Previsão de Falhas em Servidores

Projeto desenvolvido no âmbito da unidade curricular de **Inteligência Artificial (3.º Ano — Licenciatura em Engenharia Informática, ISLA Gaia)** por **Alexandre Almeida** (Docente: Prof. Jorge Duque).

O sistema implementa uma solução ponta-a-ponta de **Classificação Supervisionada** (Dummy, Regressão Logística e Random Forest regularizada), **Explicabilidade Global e Local (XAI)** e **Retreinamento Contínuo Human-in-the-Loop (HITL)** com validação *anti-poisoning* e *Quality Gate*.

---

## Estrutura do Repositório

```text
ISLA-IA-AnaliseLogs-Servidores/
├── config/
│   └── settings.py                     # Caminhos, semente (42), limiares e esquema de variáveis
├── src/
│   ├── __init__.py
│   ├── dataset_generator.py            # Geração determinística do corpus e fluxo de produção
│   ├── preprocessing.py                # Auditoria SHA-256, split 80/20 e ColumnTransformer
│   ├── modeling.py                     # Validação cruzada 5-Fold GridSearchCV (Baseline, LR, RF)
│   ├── evaluation.py                   # Métricas no teste isolado (N=300), limiar CV (F2), XAI e gráficos
│   ├── knowledge_base.py               # Gestão persistente da Base de Conhecimento (JSON)
│   ├── monitor_engine.py               # Motor contínuo LogMonitorAI + auditoria JSONL (SHA-256)
│   ├── human_retraining.py             # Ciclo HITL, proteção anti-poisoning e Quality Gate
│   └── main.py                         # Ponto de entrada único do pipeline completo
├── data/
│   ├── logs_servidor.csv               # Corpus histórico rotulado (1 500 registos sintéticos)
│   ├── knowledge_base.json             # Base de Conhecimento de falhas catalogadas
│   ├── unknown_logs_queue.jsonl        # Fila de logs desconhecidos / zona cinzenta para análise humana
│   └── human_resolved_logs.csv         # Histórico validado de resoluções humanas
├── outputs/
│   ├── figures/                        # Gráficos experimentais (fig1 a fig8)
│   ├── metrics/                        # experiment_summary.json e monitor_audit.jsonl
│   └── models/best_model.joblib        # Modelo Random Forest vencedor persistido
├── tests/
│   └── test_pipeline.py                # Suíte automatizada pytest (12 testes)
├── LICENSE                             # Licença MIT
├── pyproject.toml                      # Configuração do pytest
└── requirements.txt                    # Dependências Python
```

---

## Requisitos e Instalação

Requer **Python 3.10+** (testado em Python 3.12).

### Windows (PowerShell)
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### Linux / macOS
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

---

## Como Executar e Validar

### 1. Executar o Pipeline Completo
```powershell
python -m src.main
```
Este comando executa sequencialmente:
1. Auditoria de qualidade e assinatura `SHA-256` sobre `data/logs_servidor.csv` (`N = 1500`).
2. Divisão estratificada `80% / 20%` (`1200` treino / `300` teste isolado) sem *data leakage*.
3. Treino e afinação em `5-Fold StratifiedKFold` (`Baseline Dummy`, `Regressão Logística` e `Random Forest` regularizada) e controlo de *overfitting*.
4. Avaliação única no conjunto de teste isolado (`N = 300`) com limiar padrão (`0.50`) e limiar CV (`0.30`, otimizado em *out-of-fold* por $F_2$-Score).
5. Cálculo de XAI global (*Permutation Importance*, *Gini*, *Odds Ratios*) e local contrafactual.
6. Simulação do agente contínuo `LogMonitorAI`, escalamento de códigos inéditos (`512`, `618`), retreinamento HITL com *Quality Gate* e validação de reincidência.
7. Exportação das métricas em `outputs/metrics/experiment_summary.json`, auditoria em `outputs/metrics/monitor_audit.jsonl` e modelo em `outputs/models/best_model.joblib` (a geração automática de figuras em `outputs/figures/` está desativada por omissão; ativável via `executar_pipeline_completo(gerar_figuras=True)`).

### 2. Executar os Testes Automatizados (`pytest`)
```powershell
pytest -v
```
Valida os **12 testes** em `tests/test_pipeline.py` (integridade do dataset, superação da baseline, controlo de *overfitting*, ciclo completo HITL, `5` cenários parametrizados de bloqueio a *data poisoning*, determinismo `SHA-256`/`crc32`, códigos inéditos no `OneHotEncoder` e XAI/limiar CV).

---

## Dados, Licença e Privacidade

- **Dados:** O ficheiro `data/logs_servidor.csv` é um dataset sintético determinístico (`RANDOM_SEED = 42`), incluído diretamente no repositório para reprodutibilidade integral.
- **Privacidade e Segurança:** Não existem chaves, credenciais, tokens nem dados pessoais reais no código ou nos dados (os endereços de utilizador usados na simulação operacional são fictícios `@empresa.pt` e excluídos das variáveis de treino).
- **Licença:** Disponibilizado sob licença **MIT** ([LICENSE](LICENSE)).
