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
│   ├── Apresentacao_LogSentinel_IA.pptx             # Apresentação completa do projeto (12 slides)
│   ├── Auditoria_Conformidade_PDF_Enunciado.docx    # Auditoria em formato Word (.docx)
│   ├── Auditoria_Conformidade_PDF_Enunciado.md      # Auditoria face ao PDF preliminar e enunciado
│   ├── Relatorio_Tecnico_LogSentinel_IA.docx        # Relatório técnico completo em formato Word (.docx)
│   ├── Relatorio_Tecnico_LogSentinel_IA.md          # Relatório técnico-científico completo
│   ├── arquitetura_e_fluxo.md                       # Detalhe técnico das 5 camadas do sistema
│   └── guiao_apresentacao.md                        # Guião completo da apresentação do projeto (12 slides)
├── outputs/
│   ├── figures/                     # 8 gráficos e diagrama gerados automaticamente
│   ├── metrics/                     # experiment_summary.json e monitor_audit.jsonl
│   └── models/                      # Modelo treinado (.joblib, gerado localmente na execução)
├── src/
│   ├── dataset_generator.py         # Geração reprodutível do dataset e stream de produção
│   ├── preprocessing.py             # Auditoria SHA-256, split estratificado 80/20 e ColumnTransformer
│   ├── modeling.py                  # Baseline (Dummy), Reg. Logística e Random Forest (GridSearchCV)
│   ├── evaluation.py                # Métricas CV/Teste, threshold tuning, análise de erros, XAI e figuras
│   ├── knowledge_base.py            # Gestão CRUD da Base de Conhecimento
│   ├── monitor_engine.py            # Motor contínuo de análise e notificação ao utilizador final
│   ├── human_retraining.py          # Ciclo HITL anti-poisoning e retreinamento cumulativo com Quality Gate
│   ├── live_agent.py                # Consola contínua interativa/CLI com aprendizagem automática HITL
│   └── main.py                      # Orquestrador CLI completo do ciclo CRISP-DM
├── tests/
│   └── test_pipeline.py             # Suite de 13 testes automatizados (pytest)
├── LICENSE                          # Licença MIT
├── pyproject.toml                   # Configuração pytest
└── requirements.txt                 # Dependências Python
```

---

## 3. Resultados Experimentais (Reproduzíveis)

Avaliação no conjunto de teste isolado (**20%, N = 300**, semente `42`), após validação cruzada estratificada (`5-Fold StratifiedKFold`) e afinação de hiperparâmetros via `GridSearchCV`:

| Modelo | Accuracy | Precision | Recall | F1-Score | F2-Score | ROC-AUC | PR-AUC | FN (Crítico) | FP |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline (DummyClassifier)** | 68,67% | 28,36% | 29,23% | 28,79% | 29,05% | 0,5440 | 0,2362 | 46 | 48 |
| **Regressão Logística (Afinada)** | 90,33% | 82,14% | 70,77% | 76,03% | 72,78% | 0,9563 | 0,8943 | 19 | 10 |
| **Random Forest (Afinada, 0,50)** | **93,33%** | **92,45%** | 75,38% | **83,05%** | 78,27% | **0,9662** | **0,9171** | 16 | **4** |
| **Random Forest (Limiar CV 0,30)** | 91,00% | 78,79% | **80,00%** | 79,39% | **79,75%** | 0,9662 | 0,9171 | **13** | 14 |

- **Controlo de Sobreajustamento:** A Random Forest sem restrições apresentou *gap* `Treino − CV` de **0,1921** em F1 (`1,0000` treino vs. `0,8079` CV); a regularização via `GridSearchCV` (`max_depth=8`, `min_samples_leaf=3`, `min_samples_split=4`) reduziu esse *gap* em **69,6%** para **0,0584**, elevando o F1 em CV para **0,8224**.
- **Afinação de Limiar (F2-Score em CV):** A redução do limiar operacional para `0,30` em validação cruzada atinge **85,06% de Recall** em CV (`75,51%` Precision) e eleva o Recall no teste isolado de **75,38% → 80,00%** (reduzindo Falsos Negativos críticos de `16 → 13`).
- **Ciclo de Retreinamento HITL (validação *out-of-fold* 5-Fold CV):** Após escalamento e análise humana de códigos inéditos (`512` e `618`), o modelo incorporou **+57 registos validados**, elevou o Recall médio em CV de **0,7792 → 0,8079** (F1 `0,8252 → 0,8446`) e aumentou a cobertura *out-of-fold* dos novos erros de **0% → 100%**.

---

## 4. Instruções de Reprodução

### Pré-requisitos
- Python 3.12 (recomendado no Windows; o projeto inclui *fallback* vetorial em Matplotlib caso o Graphviz `dot` não esteja instalado)

### Instalação e Execução (Windows PowerShell)

```powershell
git clone https://github.com/Xandre2508/ISLA-IA-AnaliseLogs-Servidores.git
cd ISLA-IA-AnaliseLogs-Servidores

# Se já tiver um ambiente .venv em Python 3.12 configurado:
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

# Executar a suíte de 13 testes unitários e de integração
.\.venv\Scripts\python.exe -m pytest -v

# Executar todo o pipeline CRISP-DM, afinação, análise de erros, XAI, monitor contínuo e retreinamento HITL
.\.venv\Scripts\python.exe -m src.main

# Consola contínua / demo ao vivo (encaminha erros inéditos para engenharia e aprende automaticamente)
.\.venv\Scripts\python.exe -m src.live_agent
```

### Instalação e Execução (Linux / macOS)

```bash
git clone https://github.com/Xandre2508/ISLA-IA-AnaliseLogs-Servidores.git
cd ISLA-IA-AnaliseLogs-Servidores

python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Executar os testes e todo o pipeline CRISP-DM
pytest -v
python3 -m src.main
```

Os resultados estruturados são guardados em `outputs/metrics/experiment_summary.json` e todas as 8 figuras em `outputs/figures/`.
