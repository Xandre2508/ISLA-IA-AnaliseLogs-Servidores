"""Módulo de métricas finais no teste isolado, limiar F2, análise de erros e XAI."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    fbeta_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline

# De onde vêm: `FEATURE_COLUMNS` (as 6 variáveis) e `RANDOM_SEED` (42) vêm de `config/settings.py`
from config.settings import FEATURE_COLUMNS, RANDOM_SEED

# O que faz: Valores típicos de um servidor em rotina calma ("estado normal de referência")
# Porquê: Usados na explicação local (XAI contrafactual) para medir quanto cada variável altera a probabilidade
_BASELINE_OCLUSAO_ROTINA: dict[str, Any] = {
    "hora_atualizacao": 12,
    "dia_semana": 2,
    "utilizacao_ram": 50.0,
    "carga_cpu": 45.0,
    "freq_warnings_logs": 3,
    "codigo_log": "100",
}

# Mapa para converter nomes técnicos das colunas em nomes legíveis para o utilizador final
_NOMES_LEGIVEIS_XAI: dict[str, str] = {
    "utilizacao_ram": "Utilização de RAM",
    "carga_cpu": "Carga de CPU",
    "freq_warnings_logs": "Frequência de Warnings",
    "hora_atualizacao": "Hora da Atualização",
    "dia_semana": "Dia da Semana",
    "codigo_log": "Código de Log",
}


def _calcular_metricas_classificacao(
    y_test: pd.Series,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
) -> dict[str, Any]:
    """Calcula todas as métricas de classificação e a matriz de confusão."""
    # O que faz: Extrai os 4 quadrantes da matriz de confusão (TN, FP, FN, TP) comparando real vs previsto
    # De onde vêm: `y_test` vem do split 20% isolado; `y_pred` (0/1) e `y_prob` (0.0..1.0) vêm do modelo
    tn, fp, fn, tp = confusion_matrix(y_test, y_pred, labels=[0, 1]).ravel()
    return {
        "accuracy": float(accuracy_score(y_test, y_pred)),          # % global de acertos
        "precision": float(precision_score(y_test, y_pred, zero_division=0)),  # Dos alertas dados, quantos eram reais
        "recall": float(recall_score(y_test, y_pred, zero_division=0)),        # Das falhas reais, quantas apanhou
        "f1": float(f1_score(y_test, y_pred, zero_division=0)),     # Equilíbrio Precision/Recall
        "f2": float(fbeta_score(y_test, y_pred, beta=2, zero_division=0)),     # Prioriza Recall
        "roc_auc": float(roc_auc_score(y_test, y_prob)),            # Separação global em todos os cortes
        "pr_auc": float(average_precision_score(y_test, y_prob)),   # Qualidade sob classes desbalanceadas
        "brier_score": float(brier_score_loss(y_test, y_prob)),     # Calibração das probabilidades (menor = melhor)
        "log_loss": float(log_loss(y_test, np.clip(y_prob, 1e-15, 1 - 1e-15), labels=[0, 1])),
        "tp": int(tp),  # Falha real apanhada
        "fn": int(fn),  # Falha real que escapou (pior erro!)
        "fp": int(fp),  # Falso alarme
        "tn": int(tn),  # Normal previsto como normal
        "y_pred": y_pred,
        "y_prob": y_prob,
    }


def avaliar_em_teste(
    models: dict[str, Pipeline],
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> dict[str, dict[str, Any]]:
    """Avalia os 3 modelos nos 300 registos isolados usando o corte padrão de 0.50."""
    # De onde vêm: `models` vem de `treinar_e_afinar_modelos()` (`src/modeling.py`); `X_test`/`y_test` do split 80/20
    resultados: dict[str, dict[str, Any]] = {}
    for nome, pipe in models.items():
        y_pred = pipe.predict(X_test)               # Previsão binária (corte 0.50)
        y_prob = pipe.predict_proba(X_test)[:, 1]   # Probabilidade de ser classe 1 (Falha)
        resultados[nome] = _calcular_metricas_classificacao(y_test, y_pred, y_prob)
    return resultados


def avaliar_com_limiar_cv(
    model: Pipeline,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    limiar: float,
) -> dict[str, Any]:
    """Aplica ao teste isolado um limiar operacional (ex.: 0.30) definido apenas em CV."""
    # O que faz: Converte probabilidade em 0/1 usando `>= limiar` em vez de `>= 0.50`
    # De onde vem: `limiar` vem de `otimizar_limiar_cv()` (calculado só no treino, zero data leakage)
    # Porquê: Atua logo aos 30% de risco, reduzindo falhas omitidas (FN: 16 -> 13)
    y_prob = model.predict_proba(X_test)[:, 1]
    y_pred = (y_prob >= limiar).astype(int)
    metricas = _calcular_metricas_classificacao(y_test, y_pred, y_prob)
    metricas["limiar_aplicado"] = float(limiar)
    return metricas


def otimizar_limiar_cv(
    pipeline: Pipeline,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    cv: StratifiedKFold,
) -> dict[str, Any]:
    """Encontra o limiar de decisão ótimo (0.30 a 0.70) sem tocar nos dados de teste."""
    # O que faz: Gera probabilidades out-of-fold (`cross_val_predict`) só dentro dos 1200 registos de treino
    # Porquê: Cada evento é avaliado por árvores que não o viram, permitindo escolher 0.30 sem batota
    oof_probs = cross_val_predict(pipeline, X_train, y_train, cv=cv, method="predict_proba", n_jobs=1)[:, 1]
    limiares = np.round(np.arange(0.30, 0.71, 0.05), 2)
    tabela = []
    melhor_limiar, melhor_score = 0.50, -1.0

    for th in limiares:
        preds = (oof_probs >= th).astype(int)
        rec = float(recall_score(y_train, preds, zero_division=0))
        prec = float(precision_score(y_train, preds, zero_division=0))
        f1 = float(f1_score(y_train, preds, zero_division=0))
        # Fórmula F2: valoriza 4x mais o Recall porque em servidores perder uma falha é crítico
        f2 = (5 * prec * rec) / (4 * prec + rec) if (4 * prec + rec) > 0 else 0.0
        tabela.append(
            {
                "limiar": float(th),
                "precision": round(prec, 4),
                "recall": round(rec, 4),
                "f1": round(f1, 4),
                "f2_prioridade_recall": round(float(f2), 4),
            }
        )
        if f2 > melhor_score:
            melhor_score = f2
            melhor_limiar = float(th)

    return {"melhor_limiar_f2": melhor_limiar, "melhor_f2": round(float(melhor_score), 4), "varredura": tabela}


def analisar_erros(
    models: dict[str, Pipeline],
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> dict[str, Any]:
    """Analisa os perfis médios e exemplos concretos onde Logística e Random Forest erram (FN e FP)."""
    # De onde vêm: `models`, `X_test`, `y_test` vêm de `src/main.py`
    # Porquê: Ajuda a responder ao professor "porque é que a IA ainda errou aqueles 16 casos?"
    analise: dict[str, Any] = {}
    for nome in ("Regressão Logística", "Random Forest"):
        pipe = models[nome]
        df_eval = X_test.copy()
        df_eval["real"] = y_test.values
        df_eval["previsto"] = pipe.predict(X_test)
        df_eval["prob_falha"] = np.round(pipe.predict_proba(X_test)[:, 1], 4)

        # Isola Falsos Negativos (falhou e disse normal) e Falsos Positivos (normal e deu alarme)
        fns = df_eval[(df_eval["real"] == 1) & (df_eval["previsto"] == 0)]
        fps = df_eval[(df_eval["real"] == 0) & (df_eval["previsto"] == 1)]
        analise[nome] = {
            "total_teste": int(len(df_eval)),
            "n_fn": int(len(fns)),
            "n_fp": int(len(fps)),
            "fn_media_ram": round(float(fns["utilizacao_ram"].mean()), 2) if len(fns) else None,
            "fn_media_cpu": round(float(fns["carga_cpu"].mean()), 2) if len(fns) else None,
            "fn_media_warnings": round(float(fns["freq_warnings_logs"].mean()), 2) if len(fns) else None,
            "fn_por_codigo": {str(k): int(v) for k, v in fns["codigo_log"].value_counts().to_dict().items()},
            "fp_media_ram": round(float(fps["utilizacao_ram"].mean()), 2) if len(fps) else None,
            "fp_media_cpu": round(float(fps["carga_cpu"].mean()), 2) if len(fps) else None,
            "fp_media_warnings": round(float(fps["freq_warnings_logs"].mean()), 2) if len(fps) else None,
            "fp_por_codigo": {str(k): int(v) for k, v in fps["codigo_log"].value_counts().to_dict().items()},
            "exemplos_fn": fns.head(3).to_dict(orient="records"),
            "exemplos_fp": fps.head(3).to_dict(orient="records"),
        }
    return analise


def calcular_xai(
    models: dict[str, Pipeline],
    X_test: pd.DataFrame,
    y_test: pd.Series,
    seed: int = RANDOM_SEED,
) -> dict[str, Any]:
    """Calcula Explicabilidade Global (XAI): Permutation Importance, Gini e Odds Ratios."""
    rf_pipe = models["Random Forest"]
    lr_pipe = models["Regressão Logística"]

    # 1. Permutation Importance: baralha cada coluna no teste (20 repetições) e mede quanto o F1 cai
    # Porquê: É agnóstico do modelo e mede diretamente o impacto real na generalização
    perm_rf = permutation_importance(
        rf_pipe, X_test, y_test, scoring="f1", n_repeats=20, random_state=seed, n_jobs=1
    )
    perm_df = pd.DataFrame(
        {"atributo": FEATURE_COLUMNS, "perm_mean": perm_rf.importances_mean, "perm_std": perm_rf.importances_std}
    ).sort_values("perm_mean", ascending=False)

    # 2. Impureza de Gini interna da Random Forest
    # O QUE FAZ: Soma as várias colunas One-Hot (`codigo_log_100`, `_204`, ...) numa única importância lógica
    gini_agregado: dict[str, float] = {col: 0.0 for col in FEATURE_COLUMNS}
    for fname, imp in zip(rf_pipe.named_steps["prep"].get_feature_names_out(), rf_pipe.named_steps["clf"].feature_importances_):
        clean_name = fname.split("__", 1)[-1]
        chave = "codigo_log" if clean_name.startswith("codigo_log_") else clean_name
        if chave in gini_agregado:
            gini_agregado[chave] += float(imp)
    gini_df = pd.DataFrame([{"atributo": k, "gini_importance": v} for k, v in gini_agregado.items()]).sort_values(
        "gini_importance", ascending=False
    )

    # 3. Coeficientes e Odds Ratios (`e^coef`) da Regressão Logística (ex.: RAM +1 DP multiplica odds por 6.69x)
    lr_names = [n.split("__", 1)[-1] for n in lr_pipe.named_steps["prep"].get_feature_names_out()]
    lr_coefs = [
        {"feature": name, "coeficiente": round(float(coef), 4), "odds_ratio": round(float(np.exp(coef)), 4)}
        for name, coef in sorted(zip(lr_names, lr_pipe.named_steps["clf"].coef_[0]), key=lambda item: abs(item[1]), reverse=True)
    ]
    return {
        "permutation_importance": perm_df.to_dict(orient="records"),
        "gini_importance": gini_df.to_dict(orient="records"),
        "logistic_coefficients": lr_coefs,
    }


def calcular_contribuicoes_locais_modelo(model: Pipeline, evento: dict[str, Any]) -> list[dict[str, Any]]:
    """Mede quanto cada métrica aumentou/diminuiu a probabilidade de falha deste evento específico."""
    # De onde vêm: `model` vem do `LogMonitorAI`; `evento` é o log atual recebido
    linha = {col: evento[col] for col in FEATURE_COLUMNS}
    linha["codigo_log"] = str(linha["codigo_log"])
    prob_orig = float(model.predict_proba(pd.DataFrame([linha]))[0, 1])

    # O QUE FAZ: Troca uma coluna de cada vez pelo seu valor normal (`_BASELINE_OCLUSAO_ROTINA`) e vê a diferença
    # Porquê: Se tirar a RAM alta faz o risco cair 67%, sabemos que a RAM contribuiu com +67 pp no risco
    contribuicoes: list[dict[str, Any]] = []
    for col in FEATURE_COLUMNS:
        linha_cf = {**linha, col: _BASELINE_OCLUSAO_ROTINA[col]}
        prob_cf = float(model.predict_proba(pd.DataFrame([linha_cf]))[0, 1])
        contribuicoes.append({"atributo": col, "valor": linha[col], "delta_prob": round(prob_orig - prob_cf, 4)})
    contribuicoes.sort(key=lambda item: abs(item["delta_prob"]), reverse=True)
    return contribuicoes


def explicar_evento_local(
    evento: dict[str, Any],
    xai_info: dict[str, Any],
    model: Pipeline | None = None,
) -> list[str]:
    """Gera frases explicativas legíveis (XAI local) para incluir na mensagem ao utilizador/equipa."""
    # Extrai os valores do evento atual para formatar os textos em português claro
    ram = float(evento["utilizacao_ram"])
    cpu = float(evento["carga_cpu"])
    warn = int(evento["freq_warnings_logs"])
    hora = int(evento["hora_atualizacao"])
    cod = str(evento["codigo_log"])

    # Calcula impactos marginais (+pp) se o pipeline do modelo tiver sido passado
    deltas = (
        {c["atributo"]: c["delta_prob"] for c in calcular_contribuicoes_locais_modelo(model, evento)}
        if model is not None
        else {}
    )

    def _tag(attr: str) -> str:
        """Anexa etiqueta `[+XX.X pp no risco]` se a variável mexer pelo menos 1 ponto percentual."""
        delta = deltas.get(attr)
        if delta is not None and abs(delta) >= 0.01:
            return f" [{'+' if delta >= 0 else ''}{delta * 100:.1f} pp no risco]"
        return ""

    # Constrói explicações para os fatores anómalos detetados neste evento
    razoes: list[str] = []
    if ram >= 80.0:
        razoes.append(f"Utilização de RAM crítica ({ram:.1f}%){_tag('utilizacao_ram')}")
    elif ram >= 70.0:
        razoes.append(f"Utilização de RAM elevada ({ram:.1f}%){_tag('utilizacao_ram')}")
    if warn >= 10:
        razoes.append(f"Pico anómalo de warnings ({warn} avisos/15min){_tag('freq_warnings_logs')}")
    if cpu >= 75.0:
        razoes.append(f"Sobrecarga de CPU ({cpu:.1f}%){_tag('carga_cpu')}")
    if hora <= 5 or hora >= 22:
        razoes.append(f"Janela fora de horário laboral ({hora:02d}h00){_tag('hora_atualizacao')}")
    if cod != "100":
        razoes.append(f"Código de evento de falha/anomalia ({cod}){_tag('codigo_log')}")

    # Se nenhuma regra direta disparou mas o modelo vê risco num fator, reporta os top 2 contribuidores
    if model is not None and not razoes:
        for c in calcular_contribuicoes_locais_modelo(model, evento):
            if c["delta_prob"] >= 0.02 and len(razoes) < 2:
                nome_leg = _NOMES_LEGIVEIS_XAI.get(c["atributo"], c["atributo"])
                razoes.append(f"{nome_leg} ({c['valor']}) [+{(c['delta_prob'] * 100):.1f} pp no risco]")

    # Caso o evento seja totalmente normal, indica o perfil global dominante do modelo
    if not razoes:
        top_feat = xai_info["permutation_importance"][0]["atributo"]
        razoes.append(f"Perfil combinado de telemetria dentro dos limites (principal peso global: {top_feat})")
    return razoes
