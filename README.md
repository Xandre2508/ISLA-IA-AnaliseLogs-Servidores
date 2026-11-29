# LogSentinel IA — Análise Contínua de Logs de Servidores e Classificação Supervisionada

> **Unidade Curricular:** Inteligência Artificial (3.º Ano) — Licenciatura em Engenharia Informática  
> **Instituição:** ISLA — Instituto Politécnico de Gestão e Tecnologia (Vila Nova de Gaia)  
> **Estudante:** Alexandre Almeida (`a22505778`)  
> **Docente:** Prof. Jorge Duque  
> **Ano Académico:** 2026–2027  

---

## 1. Enquadramento e Fluxo da Solução

O **LogSentinel IA** é um sistema de Inteligência Artificial supervisionada concebido para correr continuamente num servidor empresarial, analisando em tempo real logs de eventos e telemetria computacional (`hora_atualizacao`, `dia_semana`, `utilizacao_ram`, `carga_cpu`, `freq_warnings_logs`, `codigo_log`).

O motor operacional implementa um ciclo inteligente de decisão e aprendizagem contínua (*Human-in-the-Loop*):

1. **Operação Normal (`codigo_log = 100` e baixa probabilidade):** apenas regista telemetria em auditoria, sem gerar ruído.
2. **Erro Conhecido (conhecimento já adquirido):** quando o modelo deteta risco de falha para um padrão catalogado na Base de Conhecimento (`data/knowledge_base.json`), a IA **entra imediatamente em contacto com o utilizador final**, apresentando o diagnóstico explicado (XAI) e os passos concretos de resolução.
3. **Erro Desconhecido / Padrão Inédito:** quando ocorre um código sem solução catalogada ou previsão na zona cinzenta de incerteza, o sistema **guarda integralmente o log bruto e metadados** em `data/unknown_logs_queue.jsonl` e **envia um alerta à equipa humana** para investigar a causa raiz e encontrar a solução.
4. **Retreinamento Contínuo (*Human-in-the-Loop*):** após os engenheiros validarem o rótulo e registarem a solução encontrada, o módulo `src/human_retraining.py` valida a integridade contra *data poisoning* (limites físicos + hash **SHA-256**), atualiza a Base de Conhecimento, retreina a Random Forest com validação por *Quality Gate* e promove o modelo evoluído para produção — passando a resolver automaticamente futuras recorrências desse erro junto do utilizador final.

![Arquitetura e Fluxo Contínuo](outputs/figures/fig1_arquitetura_fluxo.png)

---

## 2. Estrutura do Repositório

```text
ISLA-IA-AnaliseLogs-Servidores/
├── config/
│   └── settings.py                  # Hiperparâmetros, limiares, semente (42) e caminhos
├── data/
│   ├── logs_servidor.csv            # Dataset estruturado (N = 1500 registos, 0 nulos)
│   ├── knowledge_base.json          # Base de Conhecimento com erros e soluções para o utilizador final
│   ├── unknown_logs_queue.jsonl     # Fila persistente de logs desconhecidos para análise humana
│   └── human_resolved_logs.csv      # Registos validados por humanos incorporados no retreino
├── docs/
│   ├── Apresentacao_LogSentinel_IA.pptx  # Apresentação completa do projeto (12 slides)
│   ├── arquitetura_e_fluxo.md          # Detalhe técnico das 5 camadas do sistema
│   └── guiao_apresentacao.md           # Guião completo da apresentação do projeto (12 slides)
├── outputs/
│   ├── figures/                     # 7 gráficos e diagrama gerados automaticamente
│   ├── metrics/                     # experiment_summary.json e monitor_audit.jsonl
│   └── models/                      # Modelo treinado (.joblib, gerado localmente na execução)
├── src/
│   ├── dataset_generator.py         # Geração reprodutível do dataset e stream de produção
│   ├── preprocessing.py             # Auditoria SHA-256, split estratificado 80/20 e ColumnTransformer
│   ├── modeling.py                  # Baseline (Dummy), Reg. Logística e Random Forest (GridSearchCV)
│   ├── evaluation.py                # Métricas CV/Teste, threshold tuning, análise de erros, XAI e figuras
│   ├── knowledge_base.py            # Gestão CRUD da Base de Conhecimento
│   ├── monitor_engine.py            # Motor contínuo de análise e notificação ao utilizador final
│   ├── human_retraining.py          # Ciclo HITL anti-poisoning e retreinamento com Quality Gate
│   └── main.py                      # Orquestrador CLI completo do ciclo CRISP-DM
├── tests/
│   └── test_pipeline.py             # Suite de 5 testes automatizados (pytest)
├── LICENSE                          # Licença MIT
├── pyproject.toml                   # Configuração pytest
└── requirements.txt                 # Dependências Python
```

---

## 3. Resultados Experimentais (Reproduzíveis)

Avaliação no conjunto de teste isolado (**20%, N = 300**, semente `42`), após validação cruzada estratificada (`5-Fold StratifiedKFold`) e afinação de hiperparâmetros via `GridSearchCV`:

| Modelo | Accuracy | Precision | Recall | F1-Score | ROC-AUC | PR-AUC | FN (Crítico) | FP |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline (DummyClassifier)** | 68,67% | 28,36% | 29,23% | 28,79% | 0,5440 | 0,2362 | 46 | 48 |
| **Regressão Logística (Afinada)** | 90,33% | 82,14% | 70,77% | 76,03% | 0,9563 | 0,8943 | 19 | 10 |
| **Random Forest (Afinada)** | **93,33%** | **92,45%** | **75,38%** | **83,05%** | **0,9662** | **0,9171** | **16** | **4** |

- **Controlo de Sobreajustamento:** A Random Forest sem restrições apresentou *gap* `Treino − CV` de **0,1921** em F1 (`1,0000` treino vs. `0,8079` CV); a regularização via `GridSearchCV` (`max_depth=8`, `min_samples_leaf=3`, `min_samples_split=4`) reduziu esse *gap* em ~70% para **0,0584**, elevando o F1 em CV para **0,8224**.
- **Afinação de Limiar (F2-Score em CV):** A redução do limiar operacional para `0,30` em validação cruzada permite atingir **85,06% de Recall** (priorizando a deteção de falhas críticas) com `75,51%` de Precision.
- **Ciclo de Retreinamento HITL:** Após escalamento e análise humana de códigos inéditos (`512` e `618`), o modelo incorporou **+57 registos validados**, elevou o Recall médio em CV de **0,7792 → 0,7997** (F1 `0,8252 → 0,8372`) e aumentou a cobertura automática dos novos erros de **0% → 100%**.

---

## 4. Instruções de Reprodução

### Pré-requisitos
- Python 3.12+
- Graphviz (`dot`) no sistema para regeneração do diagrama arquitetural (opcional para a lógica de ML; em Ubuntu/Debian: `sudo apt-get install graphviz`)

### Instalação e Execução

```bash
git clone https://github.com/Xandre2508/ISLA-IA-AnaliseLogs-Servidores.git
cd ISLA-IA-AnaliseLogs-Servidores

python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Executar todo o pipeline CRISP-DM, afinação, análise de erros, XAI, simulação contínua e retreinamento HITL
python3 -m src.main

# Executar a suite de testes unitários e de integração
pytest -v
```

Os resultados estruturados são guardados em `outputs/metrics/experiment_summary.json` e todas as figuras em `outputs/figures/`.
