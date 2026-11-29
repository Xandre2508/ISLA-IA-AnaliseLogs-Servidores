# Arquitetura Técnica e Fluxo Contínuo — LogSentinel IA

## 1. Visão Geral da Arquitetura

O sistema **LogSentinel IA** foi concebido segundo uma arquitetura modular em 5 camadas, alinhada com o ciclo **CRISP-DM**:

1. **Camada de Ingestão e Auditoria de Logs (`src/dataset_generator.py`, `src/preprocessing.py`)**
   - Recolhe eventos de telemetria e logs de servidor (`hora_atualizacao`, `dia_semana`, `utilizacao_ram`, `carga_cpu`, `freq_warnings_logs`, `codigo_log`).
   - Executa verificação de integridade criptográfica (**SHA-256**), ausência de nulos e limites físicos.
   - Aplica pré-processamento hermético (`ColumnTransformer` dentro de `Pipeline` Scikit-learn): `StandardScaler` nos atributos numéricos e `OneHotEncoder(handle_unknown="ignore")` em `codigo_log`.

2. **Camada de Modelação Supervisionada e Controlo de Sobreajustamento (`src/modeling.py`)**
   - Confronta uma **Baseline (`DummyClassifier`)** com **Regressão Logística** e **Random Forest**.
   - Afina hiperparâmetros via `GridSearchCV` com validação cruzada estratificada (`5-Fold StratifiedKFold`).
   - Monitoriza explicitamente o *gap* entre métricas de treino e validação cruzada, evitando sobreajustamento através de limites de profundidade (`max_depth`) e dimensão mínima de folhas (`min_samples_leaf`).

3. **Camada de Avaliação, Análise de Erros e Explicabilidade XAI (`src/evaluation.py`)**
   - Mede `Accuracy`, `Precision`, `Recall`, `F1-Score`, `ROC-AUC` e `PR-AUC`.
   - Otimiza o limiar operacional por `F2-Score` em probabilidades *out-of-fold* (priorizando a redução de Falsos Negativos críticos).
   - Calcula explicabilidade global (**Permutation Importance**, **Impureza de Gini** e **Odds Ratios**) e gera razões locais legíveis para cada evento.

4. **Camada de Monitorização Contínua e Decisão (`src/monitor_engine.py`, `src/knowledge_base.py`)**
   - **Operação Normal:** apenas registada no log de auditoria (`outputs/metrics/monitor_audit.jsonl`), sem perturbar o utilizador.
   - **Erro Conhecido:** se `codigo_log` existir em `data/knowledge_base.json` e a probabilidade ultrapassar o limiar operacional, o agente **contacta diretamente o utilizador final** apresentando o diagnóstico XAI e os passos exatos da solução.
   - **Erro Desconhecido / Incerto:** se `codigo_log` for inédito ou a probabilidade estiver na zona cinzenta, o agente **guarda o log completo** em `data/unknown_logs_queue.jsonl` e **escala para a equipa humana** encontrar a solução.

5. **Camada de Supervisão Humana e Retreinamento Incremental (`src/human_retraining.py`)**
   - Engenheiros humanos analisam os logs desconhecidos, atribuem o rótulo confirmado (`0`/`1`) e redigem a solução final.
   - O módulo valida os novos registos contra *data poisoning* (limites físicos + hash SHA-256), atualiza `data/knowledge_base.json`, retreina o classificador e aplica um **Quality Gate** antes de promover o modelo atualizado para produção.
