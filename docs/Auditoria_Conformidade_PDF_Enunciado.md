# Auditoria de Conformidade: PDF Preliminar vs. Enunciado da UC vs. Repositório LogSentinel IA

**Documento auditado (anexo):** *Previsão de Falhas em Servidores e Análise de Logs: Classificação Supervisionada* (PDF de 6 páginas, Alexandre Almeida, Docente: Jorge Duque, 2026–2027).  
**Referencial normativo:** Enunciado do Trabalho Prático da UC de Inteligência Artificial (Tema: Classificação Supervisionada; 1.ª Sessão: 11/11/2026; 2.ª Sessão: 25/11/2026; Ciclo Completo).  
**Implementação verificada:** Repositório `ISLA-IA-AnaliseLogs-Servidores` (código Python `src/`, testes `tests/test_pipeline.py` e [`docs/Relatorio_Tecnico_LogSentinel_IA.md`](Relatorio_Tecnico_LogSentinel_IA.md)).

---

## 1. Matriz de Conformidade por Requisito do Enunciado

| Requisito do Enunciado | Estado no PDF Anexo (6 págs.) | Lacuna / Inconsistência Detetada no PDF | Estado Atual no Repositório & Novo Relatório |
| :--- | :---: | :--- | :--- |
| **1.ª Sessão (11/11/2026):** Tema, problema, motivação, objetivos, QIs, relação com a UC, fontes/dataset, tecnologias, bibliografia e plano | **Parcial** | Tinha tema, motivação, questão central e 5 referências; faltavam objetivos estruturados (O1–O5), hipóteses, plano de trabalho detalhado e página 2 estava totalmente em branco. | **100% Conforme** — Secção 1 do novo relatório formaliza objetivos, 3 QIs, 2 hipóteses, ligação à UC e tabela cronológica completa. |
| **2.ª Sessão (25/11/2026):** Preparação dos dados, metodologia, arquitetura, modelos, protótipo funcional Python, testes, métricas e estratégia de validação | **Insuficiente** | Escrito no futuro (*"Na fase de testes a realizar..."*); sem código nem resultados experimentais; listava 4 *features* na pág. 5 omitindo `carga_cpu` e sem formalizar `codigo_log` na lista (embora citado no Resumo). | **100% Conforme** — Protótipo modular em `src/`, 12 testes `pytest` aprovados, auditoria SHA-256, `ColumnTransformer` sem *leakage* e 6 variáveis formalmente justificadas. |
| **Classificação Supervisionada:** Baseline + $\ge 2$ algoritmos (Reg. Logística, Random Forest, k-NN, SVM ou ensembles) | **Planeado no PDF** | Propunha `DummyClassifier`, Regressão Logística e Random Forest, mas sem implementação nem métricas comparativas reais. | **100% Conforme** — Baseline (`DummyClassifier`) + Regressão Logística + Random Forest afinados via `GridSearchCV` (`5-Fold StratifiedKFold`). |
| **Métricas adequadas e Validação Cruzada** | **Parcial** | Citava AUC-ROC, precisão, *recall* e *F1* na Introdução, mas não incluía *PR-AUC*, $F_2$-Score, *Brier Score* nem qualquer tabela de CV ou teste. | **100% Conforme** — 5-Fold CV (média $\pm$ dp) + Teste Isolado 20% (`N=300`) + controlo de *overfitting* (`gap 0,1921 → 0,0584`) + otimização de limiar em CV (`0,30` elevando *Recall* em teste para `80,00%`). |
| **Análise de Erros** | **Contraditório** | A pág. 5 afirmava *"dão especial ênfase ao Recall, uma vez que não prever um crash (falso negativo) tem um custo gigante"*, mas logo a seguir escrevia *"A análise de erros foca-se nos falsos positivos"*. Sem matrizes nem exemplos. | **100% Conforme** — Contradição corrigida: análise quantitativa e qualitativa de **Falsos Negativos (FN críticos)** e **Falsos Positivos (FP)** com médias, distribuição por código, exemplos concretos e `fig3`/`fig7`. |
| **Componente Teórica e Bibliografia Científica** | **Mínima** | Apenas 5 referências (Breiman 2001, Duque 2026, Fawcett 2006, Pedregosa et al. 2011, Wirth & Hipp 2000), sem comparação teórica de algoritmos nem teoria de desbalanceamento/XAI. | **100% Conforme** — 12 referências científicas e jurídicas verificadas (incluindo Vapnik 1998, Wolpert & Macready 1997, Saito & Rehmsmeier 2015, Fisher et al. 2019, Zhu et al. 2023, RGPD e EU AI Act). |
| **Explicabilidade, Segurança, Privacidade, Enviesamento, Ética, PI, Supervisão Humana e Conformidade Jurídica** | **Muito Incompleto** | Apenas uma frase na pág. 4 referindo *"considerou a explicabilidade e a privacidade"*, omitindo segurança, enviesamento, ética, propriedade intelectual, supervisão humana e conformidade jurídica. | **100% Conforme** — Secção 7 dedicada a todos os 8 eixos, suportada em código por XAI global + contrafactual local, SHA-256, proteção *anti-poisoning*, *Quality Gate*, auditoria `JSONL`, ciclo HITL e licença MIT. |
| **Resultados Verificáveis e Reproduzíveis** | **Ausente no PDF** | Conclusões redigidas no passado (*"A avaliação confirmou..."*) sem apresentar nenhum número experimental que sustentasse a afirmação. | **100% Conforme** — `RANDOM_SEED=42`, `zlib.crc32` determinístico, `experiment_summary.json`, 8 figuras PNG geradas automaticamente e 12/12 testes `pytest` aprovados. |

---

## 2. Melhorias Técnicas Aplicadas ao Código Durante a Auditoria

Durante a verificação técnica do repositório restaurado (`commit 9d672f0`), foram ainda detetadas e corrigidas cinco lacunas para assegurar rigor científico e portabilidade integral:

1. **Determinismo completo no retreinamento (`src/human_retraining.py`):** Substituição da função `hash()` nativa do Python (aleatorizada entre execuções via `PYTHONHASHSEED`) por `zlib.crc32` determinístico.
2. **Avaliação rigorosa *out-of-fold* no ciclo HITL (`src/human_retraining.py`):** A cobertura nos novos códigos (`512`, `618`) passou a ser medida via `cross_val_predict` (5-Fold CV *out-of-fold*) no conjunto expandido, eliminando avaliação *in-sample* sobre dados de treino (`cobertura_novos_depois = 1,00` validado *out-of-fold*).
3. **Validação em teste do limiar CV (`src/evaluation.py`, `src/main.py`):** Integrou-se a avaliação oficial no teste isolado do limiar `0,30` aprendido em CV (`Random Forest Limiar CV`), demonstrando subida de *Recall* de `75,38%` (`16 FN`) para `80,00%` (`13 FN`) e gerando `fig8_limiar_cv_teste.png`.
4. **XAI local fiel ao modelo (`src/evaluation.py`, `src/monitor_engine.py`):** `explicar_evento_local` calcula agora o impacto marginal real $\Delta P(\text{falha})$ de cada variável por oclusão contrafactual sobre o modelo treinado.
5. **Portabilidade Windows/Linux (`src/evaluation.py`, `src/main.py`):** Adicionou-se *fallback* vetorial em Matplotlib para o diagrama arquitetural quando o binário Graphviz `dot` não está instalado, normalizaram-se os caminhos em `experiment_summary.json` para relativos POSIX e garantiu-se idempotência de `monitor_audit.jsonl`.

---

## 3. Recomendações Práticas para Submissão Académica

- **Substituir o PDF preliminar** de 6 páginas pelo conteúdo consolidado em [`docs/Relatorio_Tecnico_LogSentinel_IA.md`](Relatorio_Tecnico_LogSentinel_IA.md) (eliminando a página 2 em branco e atualizando a lista de *features* para as 6 variáveis implementadas).
- **Na defesa/apresentação:** Utilizar [`docs/guiao_apresentacao.md`](guiao_apresentacao.md) e as 8 figuras em `outputs/figures/` (`fig1` a `fig8`), destacando a redução de Falsos Negativos obtida pela afinação do limiar em CV (`16 → 13`) e a demonstração ao vivo de `python -m src.main` + `pytest -v`.
