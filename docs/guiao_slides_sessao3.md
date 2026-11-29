# Guião de Apresentação — 3.ª Sessão Intermédia (16/12/2026)

**Unidade Curricular:** Inteligência Artificial (3.º Ano) — ISLA Gaia  
**Tema:** Análise Contínua de Logs e Previsão de Falhas em Servidores com Classificação Supervisionada e Retreinamento *Human-in-the-Loop*  
**Estudante:** Alexandre Almeida · **Docente:** Prof. Jorge Duque  
**Duração sugerida:** 8 a 10 minutos (10 slides objetivos)

---

## Slide 1 — Capa
- **Título:** LogSentinel IA: Análise Contínua de Logs e Classificação Supervisionada com Ciclo *Human-in-the-Loop*
- **Subtítulo:** 3.ª Sessão de Apresentação Intermédia — Resultados Preliminares e Validação (16/12/2026)
- **Identificação:** Alexandre Almeida (`a22505778`) · Licenciatura em Engenharia Informática · ISLA Gaia

---

## Slide 2 — Evolução desde a 2.ª Sessão (25/11 → 16/12)
- **O que tínhamos na 2.ª sessão:** protótipo inicial em Python (`DummyClassifier`, Regressão Logística, Random Forest base) centrado apenas em falhas pós-update.
- **Versão evoluída (3.ª sessão):**
  1. Pipeline hermético com `ColumnTransformer` (`StandardScaler` + `OneHotEncoder(handle_unknown="ignore")`), evitando assumir ordem numérica em `codigo_log`.
  2. Afinação formal de hiperparâmetros (`GridSearchCV`, `5-Fold StratifiedKFold`) e controlo explícito de sobreajustamento.
  3. Motor contínuo no servidor com **contacto direto ao utilizador final** (erros conhecidos) e **guarda de logs desconhecidos + retreinamento humano (HITL)** após análise técnica.
  4. Suite de 5 testes automatizados (`pytest`) e repositório público reprodutível no GitHub.
- *Nota de orador:* Enfatizar que agora o código fecha o ciclo completo entre previsão, explicação ao utilizador final e aprendizagem contínua com supervisão humana.

---

## Slide 3 — Arquitetura e Fluxo Contínuo da Solução
- **Visual:** Inserir `outputs/figures/fig1_arquitetura_fluxo.png`.
- **Pontos-chave:**
  - **1. Ingestão contínua:** analisa `hora_atualizacao`, `dia_semana`, `utilizacao_ram`, `carga_cpu`, `freq_warnings_logs` e `codigo_log`.
  - **2. Erro Conhecido (`knowledge_base.json`):** notifica diretamente o utilizador final com causa explicada (XAI) e passos práticos de solução.
  - **3. Erro Desconhecido / Zona Incerta:** guarda log bruto + assinatura **SHA-256** em `unknown_logs_queue.jsonl` e escala para a equipa humana.
  - **4. Retreinamento HITL:** engenheiros validam rótulo e solução → validações anti-poisoning → retreinamento com *Quality Gate*.

---

## Slide 4 — Experiências Realizadas e Controlo de Sobreajustamento
- **Visual:** Inserir `outputs/figures/fig5_curvas_aprendizagem_overfitting.png`.
- **Pontos-chave:**
  - Partição estratificada 80/20 (`N = 1500`; `1200` treino / `300` teste; `21,7%` falhas, `0` nulos).
  - `GridSearchCV` (5-Fold):
    - **Regressão Logística:** `C = 5.0`, `class_weight = None` (Gap F1 Treino-CV = `0,0032`).
    - **Random Forest Afinada:** `n_estimators = 120`, `max_depth = 8`, `min_samples_split = 4`, `min_samples_leaf = 3`.
  - **Controlo de Overfitting:** RF sem restrições memorizava o treino (`F1 treino = 1,000` vs. `CV = 0,808` → gap `0,1921`). A regularização reduziu o gap em ~70% para **`0,0584`** e subiu o F1 em CV para **`0,8224`**.

---

## Slide 5 — Resultados Preliminares: Baseline vs. Reg. Logística vs. Random Forest
- **Visual:** Inserir `outputs/figures/fig2_comparacao_modelos.png` e tabela resumo:
  - **Baseline (`DummyClassifier`):** Acc `68,67%` · Prec `28,36%` · Rec `29,23%` · F1 `28,79%` · ROC-AUC `0,5440`
  - **Regressão Logística:** Acc `90,33%` · Prec `82,14%` · Rec `70,77%` · F1 `76,03%` · ROC-AUC `0,9563`
  - **Random Forest Afinada:** **Acc `93,33%` · Prec `92,45%` · Rec `75,38%` · F1 `83,05%` · ROC-AUC `0,9662` · PR-AUC `0,9171`**
- **Afinação de Limiar (F2-Score em CV):** baixar o limiar operacional de `0,50` para `0,30` eleva o Recall em CV de `79,69%` para **`85,06%`** (priorizando zero falhas críticas despercebidas).

---

## Slide 6 — Análise de Erros e Limitações Atuais
- **Visual:** Inserir `outputs/figures/fig3_matrizes_confusao.png` e `fig7_analise_erros_e_retreino.png` (painel esquerdo).
- **Análise de Erros (Teste N = 300):**
  - Regressão Logística: `19 FN` e `10 FP` (falha interações não-lineares como CPU alta + warnings com RAM moderada).
  - Random Forest: reduziu para **`16 FN` e `4 FP`**. Os FN residuais ocorrem sobretudo em casos limítrofes (`prob ≈ 0,17–0,30` ou códigos com baixa carga de RAM).
- **Limitações identificadas:**
  1. Dataset atual é sintético controlado (embora estruturado com ruído e interações não-lineares).
  2. O sistema ainda usa `codigo_log` estruturado em vez de *parsing* direto de texto livre (*NLP/regex*) de ficheiros `syslog`.
  3. O retreinamento depende de validação humana prévia para evitar *concept drift* ou rotulagem errada.

---

## Slide 7 — Demonstração Prática do Motor Contínuo e Retreinamento HITL
- **Visual:** Inserir `outputs/figures/fig7_analise_erros_e_retreino.png` (painel direito) + excerto real de output CLI (`python3 -m src.main`).
- **Resultados da simulação em produção:**
  - `LIVE-2026-101` (cód. `100`, `p=0,02`) → `OPERACAO_NORMAL_MONITORIZADA`.
  - `LIVE-2026-102` (cód. `204`, `p=0,95`) → **`SOLUCAO_ENVIADA_UTILIZADOR_FINAL`** (passos de resolução Memory Leak para `bruno.costa@empresa.pt`).
  - `LIVE-2026-104/105/106` (códs. `512`, `618`, `999`) → **`ESCALADO_HUMANO_LOG_GUARDADO`** em `unknown_logs_queue.jsonl`.
  - **Após análise humana e retreino (+57 registos):** Recall CV sobe de `0,7792 → 0,7997`, cobertura dos erros inéditos sobe de **`0% → 100%`**, e a reincidência do código `512` passa imediatamente a notificar o utilizador final com `p = 0,98`!

---

## Slide 8 — Explicabilidade (XAI) e IA Responsável
- **Visual:** Inserir `outputs/figures/fig6_xai_importancia.png`.
- **Explicabilidade (XAI):**
  - Global (*Permutation Importance* & *Gini*): `Utilização de RAM` (`0,460` / `39,6%`), `Código de Log` (`0,239` / `25,0%`), `Frequência de Warnings` (`0,235` / `17,4%`), `Carga de CPU` (`0,021` / `10,8%`).
  - Local: cada notificação enviada ao utilizador final lista os fatores concretos do evento.
- **Segurança, Privacidade, Ética e Conformidade (RGPD & EU AI Act):**
  - **Privacidade (RGPD):** minimização de dados (sem PII nas *features* de treino) e auditoria de acesso.
  - **Cibersegurança:** verificação criptográfica **SHA-256** e validação de limites físicos contra *Data Poisoning* antes do retreino.
  - **Supervisão Humana (HITL) & EU AI Act:** zona cinzenta e códigos inéditos exigem intervenção humana obrigatória (Art. 14.º), registos auditáveis (Art. 12.º) e transparência junto do utilizador final (Art. 13.º / Art. 22.º RGPD).

---

## Slide 9 — Plano de Correções e Melhorias até à Entrega Final
1. **Calibração e Limiar Operacional em Produção:** incorporar no pipeline final a avaliação combinada de limiar `0,30` + curvas de calibração de probabilidades (*Platt / Isotonic*).
2. **Ingestão de Logs Reais Brutos:** adicionar módulo de *parsing* (`regex` / TF-IDF leve) para extrair `codigo_log` e métricas diretamente de logs Linux/Apache/Nginx reais (ex.: *Loghub*).
3. **API / Painel Operacional Leve:** disponibilizar uma interface FastAPI/Dashboard para a equipa humana aprovar logs da fila `unknown_logs_queue.jsonl` com um clique.
4. **Consolidação do Relatório Final ISLA:** finalizar revisão crítica, formatação bibliográfica APA e anexos de reprodução.

---

## Slide 10 — Conclusão e Repositório
- **Conclusão:** O LogSentinel IA valida empiricamente a vantagem da Random Forest regularizada (`F1 = 83,05%`, `AUC = 0,9662`, `FN = 16` vs. `46` da Baseline) combinada com explicabilidade XAI e retreinamento seguro *Human-in-the-Loop*.
- **Código e Testes:** [github.com/Xandre2508/ISLA-IA-AnaliseLogs-Servidores](https://github.com/Xandre2508/ISLA-IA-AnaliseLogs-Servidores) (`pytest`: 5/5 testes aprovados).
- **Perguntas?**
