# Guião de Apresentação Completa do Projeto — LogSentinel IA

**Unidade Curricular:** Inteligência Artificial (3.º Ano) — Licenciatura em Engenharia Informática (ISLA Gaia)  
**Tema:** Análise Contínua de Logs e Previsão de Falhas em Servidores com Classificação Supervisionada e Retreinamento *Human-in-the-Loop*  
**Estudante:** Alexandre Almeida (`a22505778`) · **Docente:** Prof. Jorge Duque  
**Ano Académico:** 2026–2027 · **Duração sugerida:** 10 a 12 minutos (12 slides)

---

## Slide 1 — Capa do Projeto
- **Título:** LogSentinel IA: Análise Contínua de Logs e Classificação Supervisionada de Falhas em Servidores
- **Subtítulo:** Diagnóstico Proativo ao Utilizador Final, Explicabilidade (XAI) e Retreinamento *Human-in-the-Loop*
- **Identificação:** Alexandre Almeida (`a22505778`) · Prof. Jorge Duque · ISLA Gaia (2026–2027)

## Slide 2 — 1. Enquadramento, Problema, Motivação e Conceito Operacional
- **Problema:** Gestão de incidentes em servidores tende a ser reativa (apenas após falha ou queixa do utilizador), gerando elevado tempo médio de resolução (MTTR). Os logs apresentam classes desbalanceadas (`21,7%` falhas) e interações não-lineares (`RAM × CPU × Warnings × Hora`).
- **Solução Proposta (LogSentinel IA):**
  - **Vigia contínua** no servidor sobre 6 variáveis operacionais e códigos de log.
  - **Rotina normal (`100`):** regista apenas em auditoria sem incomodar utilizadores.
  - **Erro conhecido (`knowledge_base.json`):** contacta diretamente o **utilizador final** com diagnóstico explicado (XAI) e passos práticos de resolução.
  - **Erro desconhecido / incerto:** guarda o log completo (`SHA-256`), alerta os engenheiros humanos e **retreina a IA** com esses dados validados.

## Slide 3 — 2. Objetivos, Questões de Investigação e Relação com a UC
- **Enquadramento na UC:** Tema 2 (Classificação Supervisionada), seguindo o ciclo **CRISP-DM** em alinhamento com o modelo empresarial **MIADE** (Duque, 2026).
- **Objetivos (O1–O5):** Dataset auditado sem *leakage*; comparação Baseline vs. Regressão Logística vs. Random Forest; afinação `GridSearchCV` + controlo de *overfitting*; análise de erros + XAI; motor contínuo + retreinamento HITL conforme RGPD e EU AI Act.
- **Questões de Investigação (QI 1–3) & Hipóteses (H1–H2):**
  - *QI 1:* Quanto superam um modelo linear e um ensemble uma baseline heurística em logs desbalanceados?
  - *QI 2:* Qual o efeito de `OneHotEncoder(handle_unknown="ignore")` e regularização estrutural no controlo de sobreajustamento?
  - *QI 3:* Como conciliar acuidade de um ensemble com explicabilidade ao utilizador final e supervisão humana (EU AI Act)?

## Slide 4 — 3. Revisão Bibliográfica e Comparação Crítica de Abordagens
- Enquadramento teórico em **ERM / SRM** (Vapnik, 1998) e **No Free Lunch** (Wolpert & Macready, 1997).
- Comparação crítica dos algoritmos estudados na UC (`DummyClassifier`, `Regressão Logística`, `k-NN`, `Árvores CART`, `Random Forest`, `SVM`, `Gradient Boosting`) quanto a complexidade, sensibilidade à escala, vantagens e limitações.
- **Justificação do trio selecionado:** `Baseline` (referencial mínimo) + `Regressão Logística` (interpretabilidade linear / *odds ratios*) + `Random Forest` (captura interações não-lineares com inferência sub-milissegundo no servidor).

## Slide 5 — 4. Metodologia (CRISP-DM), Dados e Pré-processamento
- **Metodologia CRISP-DM:** 6 fases executadas de ponta a ponta.
- **Dataset (`data/logs_servidor.csv`):** `N = 1500` eventos · `0` valores nulos · `1174` Normais (`78,3%`) / `326` Falhas (`21,7%`) · assinatura `SHA-256` (`828e6479…`).
- **Partição hermética:** `80%` Treino (`1200`) / `20%` Teste Isolado (`300`: `235` normais + `65` falhas), com `5-Fold StratifiedKFold`.
- **Pipeline (`src/preprocessing.py`):** `StandardScaler` nas 5 numéricas (`hora_atualizacao`, `dia_semana`, `utilizacao_ram`, `carga_cpu`, `freq_warnings_logs`) e `OneHotEncoder(handle_unknown="ignore")` em `codigo_log`, encapsulados num `ColumnTransformer` ajustado exclusivamente nos *folds* de treino (zero *data leakage*).

## Slide 6 — 5. Arquitetura em 5 Camadas e Fluxo Contínuo (`fig1_arquitetura_fluxo.png`)
- **Visual:** `outputs/figures/fig1_arquitetura_fluxo.png`.
- Percorrer da ingestão contínua até às 3 vias de decisão (`Operação Normal`, `Solução ao Utilizador Final`, `Escalamento Humano + Retreinamento HITL com Quality Gate`).

## Slide 7 — 6. Modelação, GridSearchCV e Controlo de Sobreajustamento (`fig5`)
- **Visual:** `outputs/figures/fig5_curvas_aprendizagem_overfitting.png`.
- `GridSearchCV` (5-Fold CV):
  - **Regressão Logística:** `C = 5.0` → `F1 CV = 0,7733` (`Gap = 0,0032`).
  - **Random Forest Sem Restrições:** memoriza o treino (`1,000` vs. `0,8079` CV → `Gap = 0,1921`).
  - **Random Forest Regularizada:** `n_estimators = 120`, `max_depth = 8`, `min_samples_leaf = 3`, `min_samples_split = 4` → reduz o *gap* em **~70%** para **`0,0584`** e sobe o F1 em CV para **`0,8224`**.

## Slide 8 — 7. Resultados no Conjunto de Teste Isolado (`fig2`)
- **Visual:** `outputs/figures/fig2_comparacao_modelos.png` e `fig8_limiar_cv_teste.png`.
- **Resultados em Teste (`20%`, `N = 300`, limiar `0,50`):**
  - **Baseline (`DummyClassifier`):** Acc `68,67%` · Prec `28,36%` · Rec `29,23%` · F1 `28,79%` · ROC-AUC `0,5440` (`46 FN / 48 FP`).
  - **Regressão Logística:** Acc `90,33%` · Prec `82,14%` · Rec `70,77%` · F1 `76,03%` · ROC-AUC `0,9563` · PR-AUC `0,8943` (`19 FN / 10 FP`).
  - **Random Forest Afinada (`0,50`):** **Acc `93,33%` · Prec `92,45%` · Rec `75,38%` · F1 `83,05%` · ROC-AUC `0,9662` · PR-AUC `0,9171` (`16 FN / 4 FP`)**.
  - **Random Forest (Limiar CV `0,30`):** Acc `91,00%` · Prec `78,79%` · **Rec `80,00%`** · F1 `79,39%` · **F2 `79,75%` (`13 FN / 14 FP`)**.
- **Otimização de Limiar (`F2-Score` em CV):** baixar de `0,50` para `0,30` eleva o Recall em CV de `79,69%` → **`85,06%`** (`Precision 75,51%`) e em teste de `75,38%` → **`80,00%`**.

## Slide 9 — 8. Matrizes de Confusão, Curvas ROC/PR e Análise de Erros (`fig3` e `fig4`)
- **Visual:** `outputs/figures/fig3_matrizes_confusao.png` e `fig4_curvas_roc_pr.png`.
- **Onde erra a Regressão Logística (`19 FN / 10 FP`):** fronteira linear falha interações não-lineares (`CPU 84,8% + 17 warnings + RAM 57,7%` → `p = 0,443`).
- **Onde erra a Random Forest (`16 FN / 4 FP`):** corta Falsos Positivos em **60%**; os FN residuais ocorrem na fronteira estocástica com sintoma isolado (`RAM 90,1% + CPU 32,9% + 5 warnings` → `p = 0,171`), mitigados com limiar `0,30` e zona cinzenta HITL (`0,35–0,65`).

## Slide 10 — 9. Explicabilidade (XAI) e Requisitos de IA Responsável (`fig6`)
- **Visual:** `outputs/figures/fig6_xai_importancia.png`.
- **XAI Global & Local:** *Permutation Importance* e Impureza de Gini convergem em **RAM (`39,6%` / `0,460`)**, **Código de Log (`25,0%` / `0,239`)**, **Warnings (`17,4%` / `0,235`)** e **CPU (`10,8%`)** (`Odds Ratio` RAM = `6,69×`, cód. `100` = `0,24×`). Cada alerta ao utilizador final inclui explicações locais concretas.
- **RGPD, Cibersegurança, Ética & EU AI Act:** minimização sem PII (Art. 5.º), transparência (Art. 22.º), proteção *anti-poisoning* (`0–100%`, `SHA-256`, *Quality Gate*), logging auditável (`monitor_audit.jsonl`, Art. 12.º), supervisão HITL (Art. 14.º) e licença aberta MIT.

## Slide 11 — 10. Demonstração Prática: Monitorização e Retreinamento HITL (`fig7`)
- **Visual:** `outputs/figures/fig7_analise_erros_e_retreino.png` + terminal ao vivo (`python3 -m src.main && pytest -v`).
- `100` (`p=0,02`) → auditoria; `204` (`p=0,95`) e `307` (`p=0,92`) → solução enviada diretamente ao utilizador final; `512` (TLS), `618` (NVMe) e `999` → guardados em `unknown_logs_queue.jsonl` e escalados aos humanos.
- **Após análise humana e retreino (`+57` registos, avaliação *out-of-fold* 5-Fold CV):** Recall CV sobe de `0,7792 → 0,8079`, F1 CV sobe de `0,8252 → 0,8446`, cobertura dos códigos inéditos passa de **`0% → 100%`**, e a reincidência do código `512` passa a notificar o utilizador final (`p = 0,98`); `pytest`: **12/12 testes aprovados**.

## Slide 12 — 11. Respostas às QIs, Limitações, Trabalho Futuro e Conclusão
- **Respostas às QIs:** (QI 1) RF vence largamente Baseline e Logística, confirmando H1 e H2; (QI 2) `ColumnTransformer` + `max_depth=8` cortam *overfitting* em 69,6% e o limiar CV `0,30` eleva o Recall em teste para `80,00%`; (QI 3) XAI global/local contrafactual ($\Delta P$) + HITL garantem transparência e conformidade.
- **Limitações & Trabalho Futuro:** (1) Dados sintéticos → validar com parser *regex*/NLP em logs reais (*Loghub*); (2) Integrar calibração Platt/Isotónica (`CalibratedClassifierCV`) nos limiares probabilísticos; (3) Triagem em CLI/JSONL → criar API `FastAPI`, dashboard web em `Vue 3` e camada PLN.
- **Repositório:** [github.com/Xandre2508/ISLA-IA-AnaliseLogs-Servidores](https://github.com/Xandre2508/ISLA-IA-AnaliseLogs-Servidores)
