# Previsão de Falhas em Servidores e Análise Contínua de Logs: Classificação Supervisionada, Explicabilidade (XAI) e Retreinamento *Human-in-the-Loop* (LogSentinel IA)

> **Instituição:** ISLA — Instituto Politécnico de Gestão e Tecnologia (Vila Nova de Gaia)  
> **Curso:** Licenciatura em Engenharia Informática (3.º Ano)  
> **Unidade Curricular:** Inteligência Artificial  
> **Estudante:** Alexandre Almeida (`a22505778`)  
> **Docente:** Prof. Jorge Duque  
> **Ano Académico:** 2026–2027  
> **Data do Relatório:** 29/11/2026  
> **Repositório:** [ISLA-IA-AnaliseLogs-Servidores](https://github.com/Xandre2508/ISLA-IA-AnaliseLogs-Servidores)

---

## Resumo

A gestão de infraestruturas empresariais enfrenta elevados custos de indisponibilidade quando atualizações de servidor e picos de carga originam falhas críticas (*crashes*) nos postos de trabalho e serviços corporativos. Os fluxos tradicionais de suporte operam de forma reativa, analisando registos (*logs*) apenas após a ocorrência do incidente. Este relatório apresenta a conceção, fundamentação teórica, implementação reprodutível em Python e avaliação crítica do sistema **LogSentinel IA**, desenvolvido segundo o ciclo metodológico **CRISP-DM** (*Cross-Industry Standard Process for Data Mining*) em alinhamento com o modelo empresarial **MIADE** (Duque, 2026), no âmbito do tema de **Classificação Supervisionada**.

O sistema confronta uma estimativa de referência estatística (*Baseline* via `DummyClassifier` estratificado) com dois algoritmos supervisionados — **Regressão Logística** (modelo linear paramétrico regularizado) e **Random Forest** (*ensemble* não linear baseado em árvores de decisão) — sobre um conjunto de dados auditado (`N = 1500` registos, 0 valores nulos, assinatura criptográfica SHA-256, 21,73% de classe positiva/falha) composto por seis variáveis operacionais e de registo (`hora_atualizacao`, `dia_semana`, `utilizacao_ram`, `carga_cpu`, `freq_warnings_logs` e `codigo_log`). A preparação dos dados garante ausência de fuga de informação (*data leakage*) através de partição estratificada 80/20 e de um `ColumnTransformer` com `StandardScaler` e `OneHotEncoder(handle_unknown="ignore")`, permitindo lidar com códigos de log inéditos em produção.

Após validação cruzada estratificada (`5-Fold StratifiedKFold`) e afinação de hiperparâmetros com `GridSearchCV`, a **Random Forest regularizada** atingiu no conjunto de teste isolado (`N = 300`) **93,33% de *Accuracy***, **92,45% de *Precision***, **75,38% de *Recall***, **83,05% de *F1-Score***, **0,9662 de ROC-AUC** e **0,9171 de PR-AUC**, reduzindo o sobreajustamento (*gap* `Treino − CV` em F1) em ~69,6% (de `0,1921` sem restrições para `0,0584`). Adicionalmente, a otimização de limiar orientada ao $F_2$-Score em validação cruzada (`limiar = 0,30`, sem tocar no teste) elevou o *Recall* no conjunto de teste para **80,00%** (reduzindo Falsos Negativos críticos de 16 para 13). O protótipo integra ainda explicabilidade global e local fiel ao modelo (XAI), proteção *anti-poisoning*, auditoria contínua e um ciclo *Human-in-the-Loop* (HITL) que atinge **100% de cobertura *out-of-fold*** sobre novos códigos de erro (`512` e `618`) após validação humana e aprovação por *Quality Gate*.

**Palavras-chave:** Inteligência Artificial; Classificação Supervisionada; Análise de Logs; Random Forest; Regressão Logística; CRISP-DM; Explicabilidade (XAI); *Human-in-the-Loop*; EU AI Act.

---

## 1. Definição e Enquadramento do Projeto (1.ª Sessão Intermédia — 11/11/2026)

### 1.1 Tema, Problema e Motivação

Em ambientes empresariais distribuídos por múltiplas sedes, a aplicação de atualizações de sistema fora do horário de expediente, combinada com sobrecarga de memória, contenção de CPU e degradação progressiva de serviços, provoca paragens imprevistas (*crashes*) com impacto direto na continuidade do negócio. A inspeção manual de ficheiros de *log* pelas equipas de suporte de TI é lenta, propensa a erro humano e puramente reativa: o diagnóstico apenas se inicia depois de o utilizador final perder acesso à estação de trabalho ou à aplicação.

Este projeto — enquadrado no **Tema de Classificação Supervisionada** da unidade curricular de Inteligência Artificial — aborda este problema operacional através de um sistema preditivo contínuo (**LogSentinel IA**) que classifica cada evento de servidor em dois estados: `0` (Operação Normal / Sistema Estável) ou `1` (Risco de Falha / Crash). Mais do que produzir uma predição binária isolada, a motivação prática exige fechar o ciclo operacional:
1. Eventos normais geram apenas registo de auditoria silencioso, evitando fadiga de alertas.
2. Falhas conhecidas e previamente catalogadas numa Base de Conhecimento (`data/knowledge_base.json`) desencadeiam uma notificação explicável diretamente ao utilizador final com passos acionáveis de mitigação.
3. Padrões inéditos (códigos desconhecidos) ou previsões ambíguas na zona cinzenta de probabilidade são retidos em fila persistente (`data/unknown_logs_queue.jsonl`) e escalados para supervisão humana, alimentando um ciclo seguro de aprendizagem contínua.

### 1.2 Objetivos e Questões de Investigação

O projeto organiza-se em torno de cinco objetivos operacionais e científicos:
- **O1 (Qualidade e Governança de Dados):** Construir, auditar e particionar um conjunto de dados multivariado de telemetria e logs sem valores nulos nem fuga de informação (*data leakage*), assegurando rastreabilidade criptográfica (SHA-256).
- **O2 (Modelação Comparativa):** Comparar uma *baseline* estatística sem aprendizagem real (`DummyClassifier`) com dois algoritmos supervisionados contrastantes (**Regressão Logística** e **Random Forest**).
- **O3 (Controlo de Generalização e Otimização Orientada ao Risco):** Aplicar validação cruzada estratificada (`5-Fold`), afinação sistemática via `GridSearchCV`, controlo explícito de *overfitting* e otimização de limiar para penalizar Falsos Negativos.
- **O4 (Explicabilidade e Análise de Erros):** Quantificar onde e por que erram os modelos (Falsos Negativos e Falsos Positivos) e fornecer explicabilidade global e local (XAI) compreensível por utilizadores e engenheiros.
- **O5 (Ciclo Contínuo e IA Responsável):** Implementar monitorização contínua e retreinamento *Human-in-the-Loop* (HITL) com proteção contra envenenamento de dados e conformidade com RGPD e Regulamento Europeu de IA (EU AI Act).

Daqui decorrem três **Questões de Investigação (QI)** e respetivas **Hipóteses (H)**:
- **QI1:** *Em que medida a aplicação de algoritmos de classificação supervisionada (Regressão Logística e Random Forest) melhora a previsão de falhas de sistema face a uma estimativa básica (baseline) num contexto de classes desbalanceadas?*
  - **H1:** Ambos os algoritmos supervisionados superarão largamente a *baseline* em todas as métricas discriminativas (*F1*, *Recall*, *ROC-AUC* e *PR-AUC*), sendo que a Random Forest obterá o melhor compromisso global devido às interações não lineares entre RAM, CPU, frequência de avisos e código de log.
- **QI2:** *Qual o impacto da regularização estrutural (`max_depth`, `min_samples_leaf`, `min_samples_split`) e da afinação do limiar de decisão em validação cruzada sobre o controlo de sobreajustamento e a redução de Falsos Negativos críticos?*
  - **H2:** A regularização estrutural reduzirá substancialmente o hiato entre treino e validação cruzada face a uma Random Forest sem restrições, e o ajuste do limiar por $F_2$-Score em CV aumentará o *Recall* no conjunto de teste isolado sem comprometer a utilidade operacional.
- **QI3:** *Como conciliar o poder preditivo de um modelo ensemble não linear com a explicabilidade exigida aos utilizadores finais e os requisitos de supervisão humana e segurança jurídica?*

### 1.3 Relação com os Conteúdos Programáticos e Plano de Trabalho

O trabalho articula diretamente os conteúdos da UC de Inteligência Artificial: formulação de problemas de aprendizagem supervisionada, preparação de atributos numéricos e categóricos, modelos lineares probabilísticos, árvores de decisão e *ensembles*, validação cruzada estratificada, matrizes de confusão, curvas ROC e Precision-Recall, tratamento de *overfitting*, explicabilidade e dimensões ético-legais de IA responsável.

| Marco / Sessão | Data | Âmbito e Entregáveis | Estado |
| :--- | :---: | :--- | :--- |
| **1.ª Sessão Intermédia** | 11/11/2026 | Definição do problema, motivação, objetivos, QIs, identificação do dataset/fontes, tecnologias e bibliografia inicial. | Concluído e consolidado |
| **2.ª Sessão Intermédia** | 25/11/2026 | Preparação dos dados, metodologia CRISP-DM, arquitetura, seleção de algoritmos, métricas, estratégia de validação e protótipo inicial em Python. | Concluído e expandido |
| **Consolidação Final** | 29/11/2026 (atual) | Protótipo completo reproduzível (`src/`), 12 testes `pytest`, otimização de limiar sem fuga, XAI fiel ao modelo, retreinamento HITL e relatório técnico integral. | Concluído e verificado |

---

## 2. Fundamentação Teórica e Revisão da Literatura

### 2.1 Aprendizagem Supervisionada, ERM/SRM e *No Free Lunch*

Na aprendizagem supervisionada binária, dado um conjunto de treino $\mathcal{D} = \{(\mathbf{x}_i, y_i)\}_{i=1}^{N}$ com $\mathbf{x}_i \in \mathcal{X}$ e $y_i \in \{0, 1\}$, procura-se uma função de hipótese $h \in \mathcal{H}$ que minimize o risco esperado sobre a distribuição conjunta desconhecida $P(\mathbf{X}, Y)$. Conforme estabelecido pela teoria da aprendizagem estatística de Vapnik (1998), a **Minimização do Risco Empírico (ERM)** otimiza apenas o erro observado na amostra de treino, podendo conduzir ao sobreajustamento (*overfitting*) quando a capacidade (dimensão VC) da classe $\mathcal{H}$ é excessiva face ao volume de dados. A **Minimização do Risco Estrutural (SRM)** corrige esta fragilidade ao equilibrar o ajustamento empírico com a complexidade da hipótese (via penalização $L_2$ na Regressão Logística ou restrição de profundidade e folhas mínimas na Random Forest).

Adicionalmente, o **Teorema *No Free Lunch*** (Wolpert & Macready, 1997) demonstra que nenhum algoritmo de otimização ou aprendizagem é universalmente superior sobre todas as distribuições possíveis de problemas. Daí decorre a exigência metodológica de confrontar famílias algorítmicas com vieses indutivos distintos — uma fronteira linear suave versus particionamento ortogonal não linear — ancoradas num referencial nulo (*baseline*).

### 2.2 Análise Automatizada de Logs e Previsão de Falhas

Na literatura de engenharia de fiabilidade (*AIOps*), Zhu et al. (2023) evidenciam através do repositório *Loghub* que os registos de sistema combinam eventos categóricos discretos (códigos/modelos de mensagem) com sinais de telemetria temporal e consumo de recursos, apresentando forte desbalanceamento entre operação normal e anomalias críticas. Modelos capazes de combinar variáveis estruturadas contínuas com identificadores categóricos de evento permitem antecipar estados de degradação antes do colapso definitivo do serviço.

### 2.3 Algoritmos Selecionados e Comparação Crítica

De entre os paradigmas abordados na unidade curricular, foram selecionados três modelos complementares:

| Algoritmo | Paradigma / Viés Indutivo | Sensibilidade à Escala | Interpretabilidade | Justificação no LogSentinel IA |
| :--- | :--- | :---: | :---: | :--- |
| **`DummyClassifier` (Baseline)** | Previsão estratificada aleatória respeitando a prevalência da classe no treino | Nula | Trivial | Ponto de referência mínimo sem aprendizagem real para validar o ganho efetivo dos modelos de ML. |
| **Regressão Logística** | Fronteira de decisão linear no espaço transformado via função sigmoide; otimização convexa de *log-loss* com regularização $L_2$ | Alta (requer `StandardScaler`) | Alta (*coeficientes* e *Odds Ratios*) | Excelente referência paramétrica e interpretável; revela diretamente os limites de separabilidade linear em telemetria multivariada. |
| **Random Forest** (Breiman, 2001) | *Ensemble* por *bagging* de árvores CART descorrelacionadas via subamostragem aleatória de atributos | Invariante a transformações monótonas | Média (requer XAI: Gini / Permutação) | Captura interações não lineares (ex.: RAM alta $\times$ picos de *warnings* $\times$ código) com baixa variância, robustez a ruído e inferência rápida. |
| *Alternativas consideradas* (k-NN, CART isolada, SVM, *Gradient Boosting*) | Distância local (k-NN), árvore única (CART), margens *kernel* (SVM) ou *boosting* sequencial | Alta (k-NN/SVM) / Nula (árvores) | Variável | k-NN sofre com dimensionalidade *one-hot* e custo de inferência $O(N)$; CART única tem elevada variância; SVM RBF não fornece probabilidades nativas sem calibração adicional; *Gradient Boosting* é competitivo mas mais sensível a hiperparâmetros em amostras médias. |

Na **Regressão Logística**, a probabilidade condicional de falha é modelada por $P(Y=1 \mid \mathbf{x}) = \sigma(\mathbf{w}^\top \mathbf{x} + b) = \frac{1}{1 + e^{-(\mathbf{w}^\top \mathbf{x} + b)}}$, onde cada coeficiente padronizado $w_j$ se traduz num *Odds Ratio* $e^{w_j}$ interpretável. Contudo, sem engenharia manual de termos cruzados, a fronteira mantém-se linear no espaço das variáveis. Já na **Random Forest** (Breiman, 2001), múltiplas árvores treinadas sobre amostras *bootstrap* e subconjuntos aleatórios de atributos reduzem a variância segundo $\text{Var}(\bar{T}) = \rho \sigma^2 + \frac{1-\rho}{B}\sigma^2$, onde a descorrelação ($\rho$ baixo) permite modelar regiões não lineares complexas mantendo elevada estabilidade preditiva.

### 2.4 Metodologia CRISP-DM, MIADE e Métricas para Classes Desbalanceadas

O ciclo completo segue a metodologia **CRISP-DM** (Wirth & Hipp, 2000) em seis fases iterativas (*Business Understanding*, *Data Understanding*, *Data Preparation*, *Modeling*, *Evaluation*, *Deployment*), articulando-se com o modelo empresarial **MIADE** (Duque, 2026) ao integrar modelos preditivos tabulares com camadas de explicabilidade e apoio operacional à decisão.

Como demonstram Fawcett (2006) e, especificamente para conjuntos desbalanceados, Saito & Rehmsmeier (2015), a *Accuracy* isolada pode ser enganadora quando a classe negativa domina (no nosso caso, ~78,3% dos registos são normais). Mesmo a curva **ROC** pode parecer otimista porque a Taxa de Falsos Positivos ($\text{FPR} = \frac{\text{FP}}{\text{FP}+\text{TN}}$) dilui falsos alarmes num denominador grande ($\text{TN}$). Consequentemente, a avaliação combina:
- **PR-AUC (*Average Precision*):** foca exclusivamente a relação entre *Precision* e *Recall* na classe minoritária positiva (falhas);
- **$F_1$-Score e $F_2$-Score:** onde $F_\beta = (1+\beta^2)\frac{\text{Precision}\cdot\text{Recall}}{\beta^2\,\text{Precision}+\text{Recall}}$; com $\beta=2$, o *Recall* recebe peso quatro vezes superior ao da *Precision*, refletindo o custo assimétrico de um Falso Negativo (um *crash* não antecipado paralisa postos de trabalho);
- **Brier Score e *Log Loss*:** avaliam a qualidade da calibração probabilística, fundamental porque o motor operacional toma decisões com base em limiares e zonas cinzentas de probabilidade;
- **Explicabilidade por Permutação (*Permutation Importance*):** seguindo Fisher, Rudin & Dominici (2019), mede a degradação do $F_1$ quando cada variável é permutada aleatoriamente no conjunto de teste, evitando o viés da impureza de Gini a favor de variáveis contínuas de alta cardinalidade.

---

## 3. Metodologia, Dados e Preparação de Recursos (2.ª Sessão Intermédia — 25/11/2026)

### 3.1 Estrutura do Dataset e Reconciliação com o Documento Preliminar

No documento preliminar (PDF anexo), o caso de uso identificava quatro atributos principais na secção de variáveis (`Hora da Atualização`, `Dia da Semana`, `Utilização de RAM`, `Frequência de Warnings nos Logs`) e mencionava `códigos de log` no Resumo. Na consolidação do protótipo **LogSentinel IA**, a modelação foi formalizada com **6 variáveis preditivas** em [`config/settings.py`](../config/settings.py) e [`src/dataset_generator.py`](../src/dataset_generator.py), incorporando explicitamente `carga_cpu` e `codigo_log` por refletirem mecanismos causais distintos de falha (*memory leak* vs. contenção de CPU/deadlock vs. assinaturas de erro específicas):

| Variável | Tipo | Intervalo / Domínio | Papel no Sistema |
| :--- | :--- | :---: | :--- |
| `hora_atualizacao` | Numérica (int) | `0` – `23` | Captura janelas noturnas de manutenção (`<= 5h` ou `>= 22h`). |
| `dia_semana` | Numérica (int) | `0` – `6` | Identifica intervenções de fim de semana ou dias úteis. |
| `utilizacao_ram` | Numérica (float) | `20,0%` – `99,5%` | Indicador primário de exaustão de memória e *memory leaks*. |
| `carga_cpu` | Numérica (float) | `10,0%` – `99,5%` | Mede saturação de processamento e contenção de *threads*. |
| `freq_warnings_logs` | Numérica (int) | `0` – `21` (histórico) | Número de avisos registados por janela temporal de 15 minutos. |
| `codigo_log` | Categórica (str) | `100`, `204`, `307`, `409`, `999` (+ inéditos) | Identificador discreto do evento (`100` rotina; `204/307/409` erros; `999` anómalo). |
| **`estado_servidor`** *(target)* | Binária (int) | `{0, 1}` | `0 = Sistema Estável`, `1 = Risco de Crash / Falha`. |

O conjunto de dados histórico (`data/logs_servidor.csv`), gerado de forma determinística (`RANDOM_SEED = 42`), é auditado automaticamente por [`auditar_dataset`](../src/preprocessing.py):
- **Dimensão:** `N = 1500` registos (`0` valores nulos, `0` registos duplicados nas *features*).
- **Integridade Física:** `limites_fisicos_validos = True` (RAM e CPU em $[0, 100]$, *warnings* em $[0, 200]$, horas em $[0, 23]$, dias em $[0, 6]$, alvo em $\{0, 1\}$).
- **Distribuição de Classes:** `1174` eventos Normais (`78,27%`) e `326` eventos de Falha (`21,73%`).
- **Assinatura Criptográfica (SHA-256):** `3a1a4f2870ce5fc0690eed05f970c3bd10b34152796de9f4eb8a532ff97da350`.

> **Nota de Transparência Científica:** O dataset histórico combina distribuições horárias e correlações realistas entre código de evento, RAM, CPU e *warnings* com termos de interação não linear (ex.: sobrecarga conjunta $\text{RAM} > 75\% \land \text{CPU} > 68\%$, cascata de *warnings*, saturação noturna) e ruído estocástico ($\mathcal{N}(0, 0{,}22)$ no *logit*), evitando separabilidade artificial trivial. Contudo, por se tratar de dados sintéticos controlados e não de telemetria empresarial real, esta origem é explicitamente analisada como limitação na Secção 8.

### 3.2 Partição Estratificada e Pipeline sem Fuga de Informação (*Data Leakage*)

Em [`src/preprocessing.py`](../src/preprocessing.py), os dados são divididos antes de qualquer transformação estatística em **80% Treino (`N = 1200`)** e **20% Teste Isolado (`N = 300`: 235 normais e 65 falhas)** usando `train_test_split(..., stratify=y, random_state=42)`.

O pré-processamento é encapsulado num `ColumnTransformer` dentro de cada `Pipeline` do `scikit-learn` (Pedregosa et al., 2011), garantindo que médias, desvios-padrão e categorias sejam ajustados **exclusivamente sobre os *folds* de treino**:
- Atributos numéricos: `StandardScaler` para a Regressão Logística (e *Baseline*); `"passthrough"` para a Random Forest (invariante a escalas monótonas).
- Atributo categórico (`codigo_log`): `OneHotEncoder(handle_unknown="ignore", sparse_output=False)`. A opção `handle_unknown="ignore"` é crítica tanto em engenharia de software como em segurança operacional: evita assumir ordem numérica falsa entre códigos (`100 < 204 < 512`) e garante que códigos inéditos em produção (`512`, `618`, `777`) não provoquem falhas de execução em inferência.

---

## 4. Arquitetura Operacional, Modelação e Controlo de Sobreajustamento

### 4.1 Arquitetura em 5 Camadas e Fluxo Contínuo

A solução organiza-se numa arquitetura modular em 5 camadas (documentada em [`docs/arquitetura_e_fluxo.md`](arquitetura_e_fluxo.md)):

![Arquitetura e Fluxo Contínuo LogSentinel IA](../outputs/figures/fig1_arquitetura_fluxo.png)

1. **Ingestão e Auditoria** ([`src/dataset_generator.py`](../src/dataset_generator.py), [`src/preprocessing.py`](../src/preprocessing.py)): validação de esquema, intervalos físicos e integridade SHA-256.
2. **Modelação e Regularização** ([`src/modeling.py`](../src/modeling.py)): treino e afinação de *Baseline*, Regressão Logística e Random Forest via `GridSearchCV` com `5-Fold StratifiedKFold`.
3. **Avaliação, Análise de Erros e XAI** ([`src/evaluation.py`](../src/evaluation.py)): cálculo de métricas discriminativas e probabilísticas, otimização de limiar em CV, decomposição FN/FP, XAI global e atribuição local por oclusão.
4. **Motor Contínuo e Base de Conhecimento** ([`src/monitor_engine.py`](../src/monitor_engine.py), [`src/knowledge_base.py`](../src/knowledge_base.py)): triagem em tempo real em três ramos:
   - **Operação Normal:** apenas registado em `outputs/metrics/monitor_audit.jsonl`.
   - **Erro Conhecido (`codigo_log` na Base de Conhecimento e $P(\text{falha}) \ge \text{limiar}$):** envia notificação ao utilizador final com confiança da IA, fatores XAI locais e passos concretos de resolução.
   - **Erro Desconhecido / Zona Cinzenta ($[0{,}35; 0{,}65)$ ou código inédito):** guarda o *payload* completo com hash SHA-256 em `data/unknown_logs_queue.jsonl` e alerta a equipa humana.
5. **Supervisão Humana e Retreinamento Incremental** ([`src/human_retraining.py`](../src/human_retraining.py)): validação anti-envenenamento, atualização da Base de Conhecimento, expansão determinística validada de amostras laboratoriais (`zlib.crc32`) e promoção condicionada a **Quality Gate** ($F_1$ e *Recall* em CV não podem regredir mais do que `0,015`).

### 4.2 Afinação de Hiperparâmetros e Controlo de Sobreajustamento

Os hiperparâmetros foram selecionados exclusivamente nos 1200 registos de treino por `GridSearchCV` (`5-Fold StratifiedKFold`, métrica de *refit* `f1`, `n_jobs=1` para reprodutibilidade determinística):
- **Regressão Logística:** grelha `C ∈ {0.05, 0.1, 0.5, 1.0, 5.0, 10.0}` e `class_weight ∈ {None, "balanced"}`. Melhor configuração: `C = 5.0`, `class_weight = None`.
- **Random Forest:** grelha `n_estimators = 120`, `max_depth ∈ {6, 8, 10}`, `min_samples_split ∈ {4, 8}`, `min_samples_leaf ∈ {3, 5}`, `class_weight ∈ {None, "balanced"}`. Melhor configuração: `n_estimators = 120`, `max_depth = 8`, `min_samples_leaf = 3`, `min_samples_split = 4`, `class_weight = None`.

Para evidenciar o controlo de *overfitting*, comparou-se uma **Random Forest Sem Restrições** (`max_depth=None, min_samples_split=2, min_samples_leaf=1`) com a versão regularizada:

| Configuração | Accuracy Treino (CV) | Accuracy Validação (CV) | F1 Treino (CV) | F1 Validação (CV) | *Gap* F1 (`Treino − CV`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Regressão Logística (Afinada)** | `0,9056` | `0,9042` | `0,7765` | `0,7733` | `0,0032` |
| **RF Sem Restrições** *(risco overfit)* | `1,0000` | `0,9183` | `1,0000` | `0,8079` | **`0,1921`** |
| **Random Forest Afinada** *(regularizada)* | `0,9502` | **`0,9250`** | `0,8808` | **`0,8224`** | **`0,0584`** (-69,6%) |

A árvore sem restrições memoriza integralmente os *folds* de treino (`1,0000` em Accuracy e F1), gerando um desvio de `0,1921`. As restrições estruturais cortam esse *gap* em **69,6%** (para `0,0584`) e elevam simultaneamente o $F_1$ em validação cruzada de `0,8079` para **`0,8224`**, como ilustra a curva de aprendizagem abaixo.

![Curva de Aprendizagem e Controlo de Sobreajustamento](../outputs/figures/fig5_curvas_aprendizagem_overfitting.png)

---

## 5. Avaliação Experimental, Otimização de Limiar e Análise de Erros

### 5.1 Resultados em Validação Cruzada (5-Fold StratifiedKFold, N = 1200)

| Modelo | Accuracy | Precision | Recall | F1-Score | F2-Score | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline (`DummyClassifier`)** | `0,6875 ± 0,0134` | `0,2625 ± 0,0312` | `0,2415 ± 0,0297` | `0,2516 ± 0,0304` | `0,2454 ± 0,0300` | `0,5265 ± 0,0189` |
| **Regressão Logística (`C=5.0`)** | `0,9042 ± 0,0112` | `0,7961 ± 0,0361` | `0,7545 ± 0,0531` | `0,7733 ± 0,0310` | `0,7616 ± 0,0431` | `0,9301 ± 0,0164` |
| **Random Forest (Regularizada)** | **`0,9250 ± 0,0095`** | **`0,8528 ± 0,0504`** | **`0,7968 ± 0,0319`** | **`0,8224 ± 0,0202`** | **`0,8065 ± 0,0232`** | **`0,9484 ± 0,0072`** |

### 5.2 Resultados no Conjunto de Teste Isolado (20%, N = 300)

A avaliação final foi executada uma única vez sobre os 300 registos isolados (`235` Normais, `65` Falhas), incluindo também o desempenho da **Random Forest com o limiar `0,30` determinado exclusivamente em validação cruzada** (secção 5.3):

| Modelo | Accuracy | Precision | Recall | F1-Score | F2-Score | ROC-AUC | PR-AUC | Brier | Log Loss | TP | FN | FP | TN |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline (`Dummy`)** | 68,67% | 28,36% | 29,23% | 28,79% | 29,05% | 0,5440 | 0,2362 | 0,3133 | 10,8223 | 19 | 46 | 48 | 187 |
| **Regressão Logística** | 90,33% | 82,14% | 70,77% | 76,03% | 72,78% | 0,9563 | 0,8943 | 0,0654 | 0,2219 | 46 | 19 | 10 | 225 |
| **Random Forest (`0,50`)** | **93,33%** | **92,45%** | 75,38% | **83,05%** | 78,27% | **0,9662** | **0,9171** | **0,0550** | **0,1932** | 49 | 16 | **4** | **231** |
| **RF (Limiar CV `0,30`)** | 91,00% | 78,79% | **80,00%** | 79,39% | **79,75%** | 0,9662 | 0,9171 | 0,0550 | 0,1932 | **52** | **13** | 14 | 221 |

![Comparação de Desempenho no Conjunto de Teste Isolado](../outputs/figures/fig2_comparacao_modelos.png)

![Matrizes de Confusão no Conjunto de Teste Isolado](../outputs/figures/fig3_matrizes_confusao.png)

![Curvas ROC e Precision-Recall Comparativas](../outputs/figures/fig4_curvas_roc_pr.png)

Principais conclusões quantitativas no teste isolado:
1. Face à *Baseline*, a Regressão Logística aumenta o *F1-Score* em **+47,24 pontos percentuais (pp)** (`28,79% → 76,03%`) e o *PR-AUC* de `0,2362` para `0,8943`.
2. A **Random Forest** supera a Regressão Logística em todas as métricas: +3,00 pp em *Accuracy*, +10,31 pp em *Precision* (reduzindo Falsos Positivos em **60%**, de 10 para 4), +4,61 pp em *Recall*, +7,02 pp em *F1-Score*, melhor *PR-AUC* (`0,9171` vs. `0,8943`) e menor erro probabilístico (*Brier Score* `0,0550` vs. `0,0654`).

### 5.3 Otimização de Limiar Orientada ao Custo Operacional ($F_2$-Score em CV)

Em manutenção preventiva, deixar escapar uma falha crítica (Falso Negativo) acarreta interrupção operacional muito superior ao custo de verificar um falso alarme (Falso Positivo). A varredura de limiares de `0,30` a `0,70` sobre probabilidades *out-of-fold* no treino (`X_train`) revelou que o limiar **`0,30`** maximiza o $F_2$-Score em CV (`0,8296`, elevando o *Recall* em CV de `79,69%` para `85,06%` com `75,51%` de *Precision*).

Ao aplicar este limiar `0,30` (definido sem qualquer acesso ao teste) no conjunto de teste isolado, o *Recall* sobe de **75,38% para 80,00%** e o $F_2$-Score sobe de `78,27%` para **`79,75%`**, evitando mais 3 *crashes* não detetados (`16 FN → 13 FN`), ao custo operacional aceitável de subir os falsos alarmes de `4 FP` para `14 FP`.

![Otimização de Limiar em CV e Impacto no Teste](../outputs/figures/fig8_limiar_cv_teste.png)

### 5.4 Análise Crítica de Erros (Falsos Negativos e Falsos Positivos)

A análise sistemática dos erros no teste isolado (`N = 300`, limiar padrão `0,50`) explica as diferenças estruturais entre os dois modelos:

| Métrica de Erro (Teste N=300) | Regressão Logística | Random Forest (`0,50`) |
| :--- | :---: | :---: |
| **Falsos Negativos (FN — Críticos)** | **19** (RAM méd. `71,62%`, CPU `57,51%`, *warn* `8,32`) | **16** (RAM méd. `68,67%`, CPU `67,14%`, *warn* `8,75`) |
| **Distribuição de FN por código** | `409`: 5, `100`: 5, `204`: 5, `999`: 2, `307`: 2 | `100`: 5, `307`: 4, `409`: 3, `204`: 3, `999`: 1 |
| **Falsos Positivos (FP — Alarmes)** | **10** (RAM méd. `77,00%`, CPU `68,76%`, *warn* `8,20`) | **4** (RAM méd. `83,10%`, CPU `64,28%`, *warn* `5,75`) |
| **Distribuição de FP por código** | `204`: 4, `307`: 4, `409`: 2 | `204`: 2, `100`: 1, `409`: 1 |

Exemplos ilustrativos extraídos de [`outputs/metrics/experiment_summary.json`](../outputs/metrics/experiment_summary.json):
1. **Falha da fronteira linear (Regressão Logística):** Evento com `hora=1`, `RAM=57,7%`, `CPU=84,8%`, `warnings=17`, `codigo=999` (`real = 1`) recebeu `p = 0,4430` na Regressão Logística (Falso Negativo na fronteira). Noutro evento de sobrecarga combinada (`hora=16`, `RAM=60,4%`, `CPU=77,0%`, `warnings=16`, `codigo=307`), a Regressão Logística ficou em `p = 0,4926` (FN por 0,74 pp).
2. **Falsos Negativos residuais da Random Forest:** Concentram-se em eventos estocásticos ou com sintoma isolado sem cascata conjunta — por exemplo, `hora=5`, `RAM=90,1%`, `CPU=32,9%`, `warnings=5`, `codigo=100` (`real=1`, `p = 0,1706`) ou `codigo=307` com `RAM=60,4%` (`p = 0,2981`, imediatamente capturado ao baixar o limiar para `0,30`!).
3. **Falsos Positivos:** Ocorrem em casos limítrofes de elevada RAM (`90,2%` com `CPU=30,6%`, `warnings=7`, `codigo=204`, `real=0`, `p=0,6688` na RF e `0,6306` na RL), que na prática constituem alertas preventivos justificados de pré-saturação de memória.

### 5.5 Demonstração Operacional e Ciclo *Human-in-the-Loop* (HITL)

A simulação do fluxo contínuo de produção (`gerar_stream_producao`) com o modelo promovido e limiar `0,30` produziu os seguintes resultados auditados:
1. `LIVE-2026-101` (`codigo=100`, `p=0,0199`) → `OPERACAO_NORMAL_MONITORIZADA` (sem alerta ao utilizador).
2. `LIVE-2026-102` (`codigo=204`, `p=0,9497`) → `SOLUCAO_ENVIADA_UTILIZADOR_FINAL` (diagnóstico de *Memory Leak* + passos de resolução enviados a `bruno.costa@empresa.pt`).
3. `LIVE-2026-103` (`codigo=307`, `p=0,9232`) → `SOLUCAO_ENVIADA_UTILIZADOR_FINAL` (diagnóstico de *Timeout* enviado a `carla.mendes@empresa.pt`).
4. `LIVE-2026-104` (`codigo=512`, `p=0,9076`), `LIVE-2026-105` (`codigo=618`, `p=0,9028`) e `LIVE-2026-106` (`codigo=999`, `p=0,0677`) → `ESCALADO_HUMANO_LOG_GUARDADO` (guardados em fila persistente com SHA-256 e notificação enviada à equipa técnica).

Após validação humana dos três casos pendentes (`512` e `618` confirmados como falha crítica `1`; `999` confirmado como flutuação transitória `0`), o ciclo HITL incorporou **`+57` registos validados** (`sha256_human_resolved`: `d439db91ecc5212122bf5650a7058ae04f79c84e696996a03270acf98d562409`) e avaliou a generalização por **validação cruzada *out-of-fold* (5-Fold CV)** no conjunto expandido (sem avaliação *in-sample*):
- **Recall CV (5-Fold):** subiu de `0,7792` → **`0,8079`** (`+2,87 pp`).
- **F1-Score CV (5-Fold):** subiu de `0,8252` → **`0,8446`** (`+1,94 pp`).
- **Cobertura dos códigos inéditos (`512`, `618`) em 5-Fold OOF CV:** passou de `0,00` (`0%`) → **`1,00` (`100%`)**, com `f1_novos_depois = 1,00` e aprovação no *Quality Gate*.
- **Reincidência do código `512` (`LIVE-2026-204-RECORRENTE`):** após promoção do modelo retreinado e atualização de `data/knowledge_base.json`, o sistema reconheceu o incidente com **`p = 0,9798`** e enviou automaticamente a solução aprendida ao utilizador final.

![Análise de Erros e Evolução após Retreinamento HITL](../outputs/figures/fig7_analise_erros_e_retreino.png)

---

## 6. Explicabilidade (XAI) Global e Local

A transparência das decisões é assegurada em dois níveis complementares em [`src/evaluation.py`](../src/evaluation.py):

1. **Explicabilidade Global (Consenso entre Métodos):**
   Tanto a **Importância por Permutação** no conjunto de teste (queda média de $F_1$ em 20 repetições) como a **Importância Relativa de Gini** da Random Forest e os ***Odds Ratios*** da Regressão Logística convergem na hierarquia causal dos atributos:
   - `utilizacao_ram`: queda de $F_1$ = **`0,4600 ± 0,0627`** | Gini = **`39,6%`** | *Odds Ratio* = **`6,69×`** (`coef = +1,9008`).
   - `codigo_log`: queda de $F_1$ = **`0,2386 ± 0,0389`** | Gini = **`25,0%`** (`codigo_log_100` apresenta `coef = -1,4240`, *Odds Ratio* = **`0,24×`**, forte fator protetor).
   - `freq_warnings_logs`: queda de $F_1$ = **`0,2348 ± 0,0395`** | Gini = **`17,4%`** | *Odds Ratio* = **`1,85×`**.
   - `carga_cpu`: queda de $F_1$ = **`0,0213 ± 0,0129`** | Gini = **`10,8%`** | *Odds Ratio* = **`1,83×`**.
   - `hora_atualizacao` (`-0,0018` perm / `4,5%` Gini) e `dia_semana` (`-0,0028` perm / `2,6%` Gini): impacto isolado residual, atuando sobretudo por interação com sobrecargas noturnas.

![Explicabilidade Global XAI — Permutação vs. Gini](../outputs/figures/fig6_xai_importancia.png)

2. **Explicabilidade Local Fiel ao Modelo (Atribuição por Oclusão Contrafactual):**
   Em vez de apresentar apenas regras estáticas, [`explicar_evento_local`](../src/evaluation.py) calcula a contribuição marginal real $\Delta P(\text{falha}) = P(\mathbf{x}) - P(\mathbf{x}_{\setminus j})$ ao substituir cada atributo $j$ por uma referência de rotina (`hora=12`, `dia=2`, `RAM=50%`, `CPU=45%`, `warnings=3`, `codigo=100`). Por exemplo, no evento `LIVE-2026-102` (`p = 95,0%`), a notificação enviada ao utilizador informa exatamente:
   - *Utilização de RAM crítica (91.4%) `[+73.9 pp no risco]`*;
   - *Código de evento de falha/anomalia (204) `[+42.2 pp no risco]`*;
   - *Pico anómalo de warnings (15 avisos/15min) `[+10.7 pp no risco]`*;
   - *Sobrecarga de CPU (78.6%) `[+3.8 pp no risco]`*.

---

## 7. Ética, Privacidade, Segurança, Enviesamento, Propriedade Intelectual e Conformidade Jurídica

Em conformidade com os requisitos do projeto e com o quadro normativo europeu, foram integradas salvaguardas técnicas e organizacionais explícitas:

- **Privacidade e Proteção de Dados (RGPD — Regulamento (UE) 2016/679):** O modelo preditivo (`FEATURE_COLUMNS`) utiliza exclusivamente métricas técnicas agregadas de servidor (`hora`, `dia`, `RAM`, `CPU`, `warnings`, `codigo_log`), respeitando o princípio de **minimização de dados** (Art. 5.º, n.º 1, alínea c). Os identificadores de contacto (`utilizador_final`) apenas são usados na camada operacional de encaminhamento de alertas e nunca entram como *features* do classificador; em ambiente produtivo real recomenda-se pseudonimização de identificadores e definição de prazos curtos de retenção dos registos de auditoria.
- **Explicabilidade e Transparência (Art. 22.º RGPD e EU AI Act):** O sistema não executa ações destrutivas autónomas (ex.: reinícios forçados ou *rollbacks* sem consentimento); apresenta notificações interpretáveis com confiança percentual e fatores locais ($\Delta P$), permitindo escrutínio humano imediato.
- **Segurança e Robustez contra Ataques Adversariais (*Data Poisoning*):** O ciclo de retreinamento incorpora defesa em profundidade em [`src/human_retraining.py`](../src/human_retraining.py): (i) validação estrita de esquema e limites físicos (RAM/CPU $\in [0, 100]$, *warnings* $\in [0, 200]$, rótulo $\in \{0, 1\}$), verificada por 5 testes parametrizados; (ii) assinatura criptográfica **SHA-256** dos *datasets* de treino, *payloads* escalados e ficheiros resolvidos; e (iii) **Quality Gate** automático que bloqueia a promoção do modelo se o $F_1$ ou o *Recall* em CV degradarem além da tolerância (`-0,015`).
- **Enviesamento (*Bias*) e Equidade Operacional:** Em infraestruturas reais, servidores com hardware mais antigo ou equipas com janelas noturnas distintas podem ser penalizados por correlações espúrias. A remoção de `servidor_id` e `utilizador_final` das variáveis preditivas impede enviesamento contra equipas ou máquinas específicas; adicionalmente, a estratificação por classe e a monitorização de falsos negativos por `codigo_log` mitigam o enviesamento estatístico contra falhas raras (classe `21,7%`).
- **Supervisão Humana e Conformidade Jurídica (EU AI Act — Regulamento (UE) 2024/1689):** Embora a análise de logs de servidores de TI não integre, por regra, as categorias de risco elevado do Anexo III do Regulamento (UE) 2024/1689 (exceto em infraestruturas críticas reguladas), a arquitetura adota por conceção (*compliance by design*) os princípios dos **Artigos 12.º e 14.º**:
  - *Artigo 12.º (Registo Automático de Eventos / Record-keeping):* rastreabilidade integral de todas as decisões em `outputs/metrics/monitor_audit.jsonl` com *timestamp*, probabilidade e ação tomada.
  - *Artigo 14.º (Supervisão Humana Efetiva):* padrões desconhecidos e casos na zona cinzenta (`0,35–0,65`) são obrigatoriamente encaminhados para decisão humana; nenhum rótulo entra no treino sem confirmação explícita da equipa de engenharia, combatendo o viés de automação.
- **Propriedade Intelectual e Licenciamento:** Todo o código-fonte original do projeto **LogSentinel IA** encontra-se sob licença aberta **MIT** ([`LICENSE`](../LICENSE)), garantindo reprodutibilidade académica e reutilização transparente. As dependências externas (`numpy`, `pandas`, `scikit-learn`, `matplotlib`, `seaborn`, `joblib`, `pytest`) operam sob licenças permissivas (BSD-3-Clause, MIT, PSF), sem utilização de dados proprietários de terceiros.

---

## 8. Reflexão Crítica, Limitações e Trabalho Futuro

### 8.1 Respostas às Questões de Investigação e Validação das Hipóteses

- **QI1 & H1 (Confirmada):** Tanto a Regressão Logística (`F1 = 76,03%`, `PR-AUC = 0,8943`) como a Random Forest (`F1 = 83,05%`, `PR-AUC = 0,9171`) superam largamente a *Baseline* (`F1 = 28,79%`, `PR-AUC = 0,2362`). A vantagem de `+7,02 pp` em F1 e a redução de 60% nos Falsos Positivos da Random Forest confirmam a importância das interações não lineares nos logs.
- **QI2 & H2 (Confirmada):** A regularização estrutural (`max_depth=8`, `min_samples_leaf=3`, `min_samples_split=4`) reduziu o *overfitting* em **69,6%** (`0,1921 → 0,0584`), e o limiar `0,30` afinado por $F_2$-Score em CV aumentou o *Recall* no teste isolado para **`80,00%`**, cortando os Falsos Negativos críticos de 16 para 13.
- **QI3 (Respondida):** A combinação de XAI global (*Permutation* + Gini), XAI local contrafactual ($\Delta P$), auditoria `JSONL`/`SHA-256` e retreinamento HITL com *Quality Gate* demonstrou ser exequível conciliar elevada acuidade preditiva com transparência e controlo humano.

### 8.2 Limitações Identificadas e Trabalho Futuro

Uma análise crítica honesta identifica quatro limitações que orientam a evolução futura do projeto:
1. **Natureza Sintética dos Dados:** Apesar do realismo estatístico e do ruído controlado, o dataset `logs_servidor.csv` é simulado. Em produção real, existem *concept drift*, alterações de formato de *log* e correlações temporais autocorrelacionadas — exigindo validação em corpora reais públicos como o *Loghub* (Zhu et al., 2023) e validação temporal (*TimeSeriesSplit*).
2. **Calibração Probabilística Explícita:** Embora o *Brier Score* da Random Forest seja reduzido (`0,0550`), árvores em *ensemble* tendem a comprimir probabilidades próximas de `0` e `1`. A integração de calibração *Platt Scaling* ou Isotónica (`CalibratedClassifierCV`) reforçará a precisão dos limiares e da zona cinzenta.
3. **Expansão de Variáveis Temporais e Janelas Deslizantes:** Substituir métricas instantâneas por agregações deslizantes (tendência de RAM nos últimos 5, 15 e 60 minutos) permitirá antecipar degradações lentas antes de o código de erro surgir.
4. **Interface Web e Camada de PLN (alinhada com o documento preliminar):** Conforme projetado na versão inicial do relatório, propõe-se acoplar os alertas e a fila de triagem HITL a uma API REST e a um *dashboard* web em **Vue 3** com aprovação humana num clique, bem como incorporar uma camada de **Processamento de Linguagem Natural (PLN)** (*parsing* de texto bruto de logs e síntese explicativa de resoluções técnicas).

---

## 9. Conclusão

O trabalho cumpriu integralmente o ciclo completo de engenharia de uma solução de Inteligência Artificial — desde a formulação do problema e fundamentação científica até à implementação verificável, reproduzível e eticamente enquadrada. Os resultados experimentais demonstram que a **Random Forest regularizada com afinação de limiar em validação cruzada** oferece uma solução robusta, explicável e de baixo sobreajustamento para a previsão preventiva de falhas em servidores (`ROC-AUC = 0,9662`, `PR-AUC = 0,9171`, `Recall = 80,00%` com limiar CV `0,30`), enquanto a arquitetura *Human-in-the-Loop* assegura evolução contínua e segura perante padrões inéditos (`100%` de cobertura *out-of-fold* após retreinamento, `12/12` testes aprovados em `pytest`).

---

## 10. Bibliografia

- Breiman, L. (2001). Random forests. *Machine Learning*, 45(1), 5–32.
- Duque, J. (2026). *MIADE: Modelo de Implementação Empresarial de Inteligência Artificial Multidomínio com Machine Learning preditivo e LLM generativo*. Vila Nova de Gaia: ISLA Gaia.
- Fawcett, T. (2006). An introduction to ROC analysis. *Pattern Recognition Letters*, 27(8), 861–874.
- Fisher, A., Rudin, C., & Dominici, F. (2019). All Models are Wrong, but Many are Useful: Learning a Variable's Importance by Studying an Entire Class of Prediction Models Simultaneously. *Journal of Machine Learning Research (JMLR)*, 20(177), 1–81.
- Pedregosa, F., Varoquaux, G., Gramfort, A., Michel, V., Thirion, B., Grisel, O., et al. (2011). Scikit-learn: Machine Learning in Python. *Journal of Machine Learning Research (JMLR)*, 12, 2825–2830.
- Saito, T., & Rehmsmeier, M. (2015). The Precision-Recall Plot Is More Informative than the ROC Plot When Evaluating Binary Classifiers on Imbalanced Datasets. *PLOS ONE*, 10(3), e0118432.
- União Europeia. (2016). *Regulamento (UE) 2016/679 do Parlamento Europeu e do Conselho (Regulamento Geral sobre a Proteção de Dados — RGPD)*. Jornal Oficial da União Europeia.
- União Europeia. (2024). *Regulamento (UE) 2024/1689 do Parlamento Europeu e do Conselho (Regulamento Inteligência Artificial — EU AI Act)*. Jornal Oficial da União Europeia.
- Vapnik, V. N. (1998). *Statistical Learning Theory*. New York: John Wiley & Sons.
- Wirth, R., & Hipp, J. (2000). CRISP-DM: Towards a standard process model for data mining. *Proceedings of the 4th International Conference on the Practical Applications of Knowledge Discovery and Data Mining*, 29–39.
- Wolpert, D. H., & Macready, W. G. (1997). No free lunch theorems for optimization. *IEEE Transactions on Evolutionary Computation*, 1(1), 67–82.
- Zhu, J., He, S., He, P., Liu, J., & Lyu, M. R. (2023). Loghub: A Large Collection of System Log Datasets for AI-driven Log Analytics. *IEEE International Symposium on Software Reliability Engineering (ISSRE)*, DOI: `10.1109/ISSRE59848.2023.00071`.
