"""Módulo de avaliação experimental, análise de erros, XAI e geração de figuras.

Implementa:
- Métricas completas no conjunto de teste isolado (20%): Accuracy, Precision,
  Recall, F1-Score, ROC-AUC, PR-AUC e matriz de confusão detalhada (TP, FN, FP, TN).
- Otimização de limiar de decisão (threshold tuning) baseada em probabilidades OOF.
- Análise aprofundada de erros (Falsos Negativos críticos e Falsos Positivos).
- Explicabilidade (XAI) global (Gini + Permutation Importance + Coeficientes Logísticos)
  e explicabilidade local por evento.
- Geração automática de gráficos limpos e diagrama arquitetural com Graphviz.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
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
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, learning_curve
from sklearn.pipeline import Pipeline

from config.settings import FEATURE_COLUMNS, FIGURES_DIR, RANDOM_SEED


def _calcular_metricas_classificacao(
    y_test: pd.Series,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
) -> dict[str, Any]:
    """Calcula métricas completas de classificação e calibração probabilística."""
    tn, fp, fn, tp = confusion_matrix(y_test, y_pred, labels=[0, 1]).ravel()
    return {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred, zero_division=0)),
        "recall": float(recall_score(y_test, y_pred, zero_division=0)),
        "f1": float(f1_score(y_test, y_pred, zero_division=0)),
        "f2": float(fbeta_score(y_test, y_pred, beta=2, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_test, y_prob)),
        "pr_auc": float(average_precision_score(y_test, y_prob)),
        "brier_score": float(brier_score_loss(y_test, y_prob)),
        "log_loss": float(log_loss(y_test, np.clip(y_prob, 1e-15, 1 - 1e-15), labels=[0, 1])),
        "tp": int(tp),
        "fn": int(fn),
        "fp": int(fp),
        "tn": int(tn),
        "y_pred": y_pred,
        "y_prob": y_prob,
    }


def avaliar_em_teste(
    models: dict[str, Pipeline],
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> dict[str, dict[str, Any]]:
    """Avalia todos os modelos no conjunto de teste isolado (limiar padrão 0,50)."""
    resultados: dict[str, dict[str, Any]] = {}
    for nome, pipe in models.items():
        y_pred = pipe.predict(X_test)
        y_prob = pipe.predict_proba(X_test)[:, 1]
        resultados[nome] = _calcular_metricas_classificacao(y_test, y_pred, y_prob)
    return resultados


def avaliar_com_limiar_cv(
    model: Pipeline,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    limiar: float,
) -> dict[str, Any]:
    """Avalia no teste isolado um limiar operacional definido exclusivamente em CV."""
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
    """Determina o limiar ótimo usando probabilidades out-of-fold apenas no treino."""
    # O QUE FAZ: Calcula probabilidades out-of-fold (cada ponto previsto por um modelo que não o treinou) apenas nos 80% de treino
    # PORQUÊ: Permite afinar o ponto de corte (0.30) sem nunca espreitar o conjunto de teste (zero data leakage)
    oof_probs = cross_val_predict(
        pipeline, X_train, y_train, cv=cv, method="predict_proba", n_jobs=1
    )[:, 1]
    limiares = np.round(np.arange(0.30, 0.71, 0.05), 2)
    tabela = []
    melhor_limiar = 0.50
    melhor_score = -1.0

    for th in limiares:
        preds = (oof_probs >= th).astype(int)
        rec = float(recall_score(y_train, preds, zero_division=0))
        prec = float(precision_score(y_train, preds, zero_division=0))
        f1 = float(f1_score(y_train, preds, zero_division=0))
        # F2-score atribui maior peso ao Recall (em servidores é pior deixar escapar uma falha do que dar alerta a mais)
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

    return {
        "melhor_limiar_f2": melhor_limiar,
        "melhor_f2": round(float(melhor_score), 4),
        "varredura": tabela,
    }


def analisar_erros(
    models: dict[str, Pipeline],
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> dict[str, Any]:
    """Realiza análise detalhada de Falsos Negativos e Falsos Positivos no teste."""
    analise: dict[str, Any] = {}
    for nome in ["Regressão Logística", "Random Forest"]:
        pipe = models[nome]
        y_pred = pipe.predict(X_test)
        y_prob = pipe.predict_proba(X_test)[:, 1]

        df_eval = X_test.copy()
        df_eval["real"] = y_test.values
        df_eval["previsto"] = y_pred
        df_eval["prob_falha"] = np.round(y_prob, 4)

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
    """Calcula explicabilidade global (Gini, Permutation Importance e Coeficientes)."""
    rf_pipe = models["Random Forest"]
    lr_pipe = models["Regressão Logística"]

    # 1. Importância por Permutação (agnóstica do modelo, medida diretamente no teste)
    # PORQUÊ: Baralha cada coluna no teste e mede quanto o F1 cai — confirma de forma justa qual o fator mais decisivo
    perm_rf = permutation_importance(
        rf_pipe,
        X_test,
        y_test,
        scoring="f1",
        n_repeats=20,
        random_state=seed,
        n_jobs=1,
    )
    perm_df = pd.DataFrame(
        {
            "atributo": FEATURE_COLUMNS,
            "perm_mean": perm_rf.importances_mean,
            "perm_std": perm_rf.importances_std,
        }
    ).sort_values("perm_mean", ascending=False)

    # 2. Importância de Gini agregada para as 6 variáveis lógicas
    prep = rf_pipe.named_steps["prep"]
    clf_rf = rf_pipe.named_steps["clf"]
    feature_names_out = prep.get_feature_names_out()
    raw_gini = clf_rf.feature_importances_

    gini_agregado: dict[str, float] = {col: 0.0 for col in FEATURE_COLUMNS}
    for fname, imp in zip(feature_names_out, raw_gini):
        clean_name = fname.split("__", 1)[-1]
        if clean_name.startswith("codigo_log_"):
            gini_agregado["codigo_log"] += float(imp)
        elif clean_name in gini_agregado:
            gini_agregado[clean_name] += float(imp)

    gini_df = pd.DataFrame(
        [
            {"atributo": k, "gini_importance": v}
            for k, v in gini_agregado.items()
        ]
    ).sort_values("gini_importance", ascending=False)

    # 3. Coeficientes padronizados da Regressão Logística
    lr_prep = lr_pipe.named_steps["prep"]
    lr_clf = lr_pipe.named_steps["clf"]
    lr_names = [n.split("__", 1)[-1] for n in lr_prep.get_feature_names_out()]
    lr_coefs = [
        {
            "feature": name,
            "coeficiente": round(float(coef), 4),
            "odds_ratio": round(float(np.exp(coef)), 4),
        }
        for name, coef in sorted(
            zip(lr_names, lr_clf.coef_[0]), key=lambda item: abs(item[1]), reverse=True
        )
    ]

    return {
        "permutation_importance": perm_df.to_dict(orient="records"),
        "gini_importance": gini_df.to_dict(orient="records"),
        "logistic_coefficients": lr_coefs,
    }


_BASELINE_OCLUSAO_ROTINA: dict[str, Any] = {
    "hora_atualizacao": 12,
    "dia_semana": 2,
    "utilizacao_ram": 50.0,
    "carga_cpu": 45.0,
    "freq_warnings_logs": 3,
    "codigo_log": "100",
}

_NOMES_LEGIVEIS_XAI: dict[str, str] = {
    "utilizacao_ram": "Utilização de RAM",
    "carga_cpu": "Carga de CPU",
    "freq_warnings_logs": "Frequência de Warnings",
    "hora_atualizacao": "Hora da Atualização",
    "dia_semana": "Dia da Semana",
    "codigo_log": "Código de Log",
}


def calcular_contribuicoes_locais_modelo(
    model: Pipeline,
    evento: dict[str, Any],
) -> list[dict[str, Any]]:
    """Calcula o impacto marginal de cada variável na probabilidade do modelo (oclusão vs. rotina)."""
    # O QUE FAZ: Simula "e se esta variável voltasse ao normal (_BASELINE_OCLUSAO_ROTINA)?", mantendo as outras fixas
    # PORQUÊ: A diferença (delta_prob) diz em pontos percentuais (+pp) quanto aquela métrica puxou o risco para cima
    linha = {col: evento[col] for col in FEATURE_COLUMNS}
    linha["codigo_log"] = str(linha["codigo_log"])
    df_orig = pd.DataFrame([linha])
    prob_orig = float(model.predict_proba(df_orig)[0, 1])

    contribuicoes: list[dict[str, Any]] = []
    for col in FEATURE_COLUMNS:
        linha_cf = dict(linha)
        linha_cf[col] = _BASELINE_OCLUSAO_ROTINA[col]
        df_cf = pd.DataFrame([linha_cf])
        prob_cf = float(model.predict_proba(df_cf)[0, 1])
        delta = prob_orig - prob_cf
        contribuicoes.append(
            {
                "atributo": col,
                "valor": linha[col],
                "delta_prob": round(delta, 4),
            }
        )
    contribuicoes.sort(key=lambda item: abs(item["delta_prob"]), reverse=True)
    return contribuicoes


def explicar_evento_local(
    evento: dict[str, Any],
    xai_info: dict[str, Any],
    model: Pipeline | None = None,
) -> list[str]:
    """Gera explicação legível por humanos (XAI local) ancorada no modelo e na telemetria."""
    razoes: list[str] = []
    ram = float(evento["utilizacao_ram"])
    cpu = float(evento["carga_cpu"])
    warn = int(evento["freq_warnings_logs"])
    hora = int(evento["hora_atualizacao"])
    cod = str(evento["codigo_log"])

    deltas_mapa: dict[str, float] = {}
    if model is not None:
        for item in calcular_contribuicoes_locais_modelo(model, evento):
            deltas_mapa[item["atributo"]] = item["delta_prob"]

    def _fmt_delta(attr: str) -> str:
        delta = deltas_mapa.get(attr)
        if delta is not None and abs(delta) >= 0.01:
            sinal = "+" if delta >= 0 else ""
            return f" [{sinal}{delta * 100:.1f} pp no risco]"
        return ""

    if ram >= 80.0:
        razoes.append(f"Utilização de RAM crítica ({ram:.1f}%){_fmt_delta('utilizacao_ram')}")
    elif ram >= 70.0:
        razoes.append(f"Utilização de RAM elevada ({ram:.1f}%){_fmt_delta('utilizacao_ram')}")
    if warn >= 10:
        razoes.append(f"Pico anómalo de warnings ({warn} avisos/15min){_fmt_delta('freq_warnings_logs')}")
    if cpu >= 75.0:
        razoes.append(f"Sobrecarga de CPU ({cpu:.1f}%){_fmt_delta('carga_cpu')}")
    if hora <= 5 or hora >= 22:
        razoes.append(f"Janela fora de horário laboral ({hora:02d}h00){_fmt_delta('hora_atualizacao')}")
    if cod != "100":
        razoes.append(f"Código de evento de falha/anomalia ({cod}){_fmt_delta('codigo_log')}")

    # Se existirem fatores do modelo com forte impacto ainda não listados, incluir top contribuidor
    if model is not None and not razoes:
        contribs = calcular_contribuicoes_locais_modelo(model, evento)
        positivas = [c for c in contribs if c["delta_prob"] >= 0.02]
        for c in positivas[:2]:
            nome_leg = _NOMES_LEGIVEIS_XAI.get(c["atributo"], c["atributo"])
            razoes.append(f"{nome_leg} ({c['valor']}) [+{(c['delta_prob'] * 100):.1f} pp no risco]")

    if not razoes:
        top_feat = xai_info["permutation_importance"][0]["atributo"]
        razoes.append(f"Perfil combinado de telemetria dentro dos limites (principal peso global: {top_feat})")
    return razoes


def _gerar_diagrama_matplotlib(output_path: Path) -> None:
    """Fallback portátil para gerar o diagrama arquitetural em Matplotlib sem Graphviz."""
    fig, ax = plt.subplots(figsize=(13.8, 7.6))
    ax.set_xlim(0, 102)
    ax.set_ylim(0, 100)
    ax.axis("off")

    def caixa(x: float, y: float, w: float, h: float, texto: str, fc: str, ec: str, fw: str = "bold") -> None:
        patch = FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.5,rounding_size=1.8",
            facecolor=fc,
            edgecolor=ec,
            linewidth=1.6,
        )
        ax.add_patch(patch)
        ax.text(x + w / 2, y + h / 2, texto, ha="center", va="center", fontsize=8.8, fontweight=fw, color="#1E293B")

    def seta(
        x1: float,
        y1: float,
        x2: float,
        y2: float,
        label: str = "",
        lx: float | None = None,
        ly: float | None = None,
        color: str = "#455A64",
        ls: str = "-",
    ) -> None:
        arr = FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>,head_length=5.5,head_width=3.2", color=color, linewidth=1.6, linestyle=ls)
        ax.add_patch(arr)
        if label:
            tx = lx if lx is not None else (x1 + x2) / 2
            ty = ly if ly is not None else (y1 + y2) / 2 + 1.8
            ax.text(tx, ty, label, ha="center", va="center", fontsize=8.0, color=color, fontweight="bold")

    ax.text(50, 96.5, "LogSentinel IA — Arquitetura em 5 Camadas e Fluxo Contínuo Human-in-the-Loop", ha="center", va="center", fontsize=12.5, fontweight="bold", color="#0F172A")

    # Linha 1: Ingestão -> Pré-processamento -> Random Forest + XAI
    caixa(2, 75, 26, 14, "1. Logs e Telemetria Contínua\n(Hora, Dia, RAM, CPU,\nWarnings, Código Log)", "#E3F2FD", "#1565C0")
    caixa(35, 75, 26, 14, "2. Pipeline Scikit-learn\n(StandardScaler +\nOneHotEncoder handle_unknown)", "#EDE7F6", "#4527A0")
    caixa(68, 75, 26, 14, "3. Random Forest Afinada + XAI\n(Probabilidade de Falha +\nContribuições Locais)", "#E8F5E9", "#2E7D32")
    seta(28.5, 82, 34.5, 82)
    seta(61.5, 82, 67.5, 82)

    # Linha 2: Motor de Decisão (alinhado ao centro)
    caixa(34, 52, 28, 13, "4. Motor de Decisão (LogMonitorAI)\nErro na Knowledge Base &\nConfiança >= Limiar CV?", "#FFF8E1", "#F57F17")
    seta(81, 74.5, 62.5, 61.5)

    # Linha 3: 3 Vias de Decisão
    caixa(2, 29, 26, 14, "Operação Normal\n(Registo em Auditoria SHA-256\nSem Alerta ao Utilizador)", "#ECEFF1", "#546E7A")
    caixa(35, 29, 26, 14, "Contacto ao Utilizador Final\n(Diagnóstico XAI + Passos\nda Knowledge Base)", "#C8E6C9", "#1B5E20")
    caixa(68, 29, 26, 14, "Guarda Log Desconhecido\n(unknown_logs_queue.jsonl\n+ Alerta Equipa Humana)", "#FFEBEE", "#C62828")
    seta(34, 56, 16, 43.5, "Normal", lx=21, ly=51.5)
    seta(48, 51.5, 48, 43.5, "Conhecido >= Limiar", lx=48, ly=47.8)
    seta(62, 56, 80, 43.5, "Inédito / Incerto", lx=75, ly=51.5)

    # Linha 4: Ciclo HITL (sem cruzamentos)
    caixa(68, 6, 26, 14, "5. Análise Humana (HITL)\nEngenheiros Validam Rótulo (0/1),\nCausa Raiz e Solução", "#FFF3E0", "#E65100")
    caixa(35, 6, 26, 14, "6. Validação & Retreinamento\nAnti-Poisoning (SHA-256) +\nAtualiza KB + Quality Gate", "#E0F7FA", "#00695C")
    seta(81, 28.5, 81, 20.5, "Fila pendente", lx=87.5, ly=24.5)
    seta(67.5, 13, 61.5, 13, "Nova\nSolução", lx=64.5, ly=16.5)
    seta(48, 20.5, 48, 28.5, "Atualiza KB", lx=54.5, ly=24.5, color="#2E7D32", ls=":")

    # Retorno externo sem cruzar caixas: Box 6 -> fundo (y=2) -> margem direita (x=98) -> Box 3
    ax.plot([48, 48, 98, 98], [5.5, 2.0, 2.0, 82.0], linestyle="--", linewidth=1.6, color="#00695C")
    seta(98.0, 82.0, 94.5, 82.0, color="#00695C", ls="--")
    ax.text(98.0, 50.0, "Promove Modelo\n(Quality Gate)", ha="center", va="center", fontsize=8.0, fontweight="bold", color="#00695C", rotation=90, bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="none"))

    fig.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def gerar_diagrama_arquitetura(output_path: Path) -> None:
    """Gera diagrama arquitetural e de fluxo contínuo em PNG (Graphviz ou fallback Matplotlib)."""
    dot_source = r'''
    digraph G {
        rankdir=TB;
        bgcolor="white";
        fontname="Helvetica";
        nodesep=0.35;
        ranksep=0.45;
        node [fontname="Helvetica", fontsize=11, style="rounded,filled", shape=box, margin="0.18,0.12"];
        edge [fontname="Helvetica", fontsize=9.5, color="#455A64"];

        subgraph cluster_monitor {
            label="Fluxo Contínuo de Ingestão e Classificação no Servidor";
            style="rounded,dashed";
            color="#90CAF9";
            fontsize=11;
            { rank=same;
              logs [label="1. Logs e Telemetria em Tempo Real\n(RAM, CPU, Warnings, Hora, Dia, Código)", fillcolor="#E3F2FD", color="#1565C0"];
              prep [label="2. Pipeline Scikit-learn\n(StandardScaler + OneHotEncoder)", fillcolor="#EDE7F6", color="#4527A0"];
              rf   [label="3. Random Forest Afinada + XAI\n(Probabilidade de Falha + Fatores)", fillcolor="#E8F5E9", color="#2E7D32"];
            }
            logs -> prep -> rf;
        }

        dec [label="4. Motor de Decisão\nErro na Base de Conhecimento &\nConfiança >= Limiar?", shape=diamond, fillcolor="#FFF8E1", color="#F57F17", style="filled"];
        rf -> dec;

        { rank=same;
          normal [label="Operação Normal\n(Registo em Auditoria\nSem Alerta ao Utilizador)", fillcolor="#ECEFF1", color="#546E7A"];
          user   [label="Contacto ao Utilizador Final\n(Apresenta Causa + Passos\nda Base de Conhecimento)", fillcolor="#C8E6C9", color="#1B5E20"];
          queue  [label="Guarda Log Desconhecido\n(unknown_logs_queue.jsonl\n+ Alerta Equipa Humana)", fillcolor="#FFEBEE", color="#C62828"];
        }

        dec -> normal [label=" Normal"];
        dec -> user   [label=" Sim (Erro Conhecido)"];
        dec -> queue  [label=" Não / Incerto (Desconhecido)"];

        subgraph cluster_hitl {
            label="Ciclo Human-in-the-Loop (HITL) e Evolução Contínua";
            style="rounded,dashed";
            color="#A5D6A7";
            fontsize=11;
            { rank=same;
              human   [label="5. Análise Humana\n(Engenheiros Encontram\nCausa, Rótulo e Solução)", fillcolor="#FFF3E0", color="#E65100"];
              retrain [label="6. Validação & Retreinamento\n(SHA-256 Anti-Poisoning,\nAtualiza KB + Retreina IA)", fillcolor="#E0F7FA", color="#00695C"];
            }
            human -> retrain [label=" Nova Solução + Dados"];
        }

        queue -> human [label=" Envia para Análise Humana"];
        retrain -> rf  [label=" Modelo Atualizado (Quality Gate)", style=dashed, color="#00695C"];
        retrain -> user [label=" Conhecimento Adquirido", style=dotted, color="#2E7D32"];
    }
    '''
    dot_bin = shutil.which("dot")
    if dot_bin:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            [dot_bin, "-Tpng", "-Gdpi=200", "-o", str(output_path)],
            input=dot_source,
            text=True,
            encoding="utf-8",
            check=True,
        )
    else:
        _gerar_diagrama_matplotlib(output_path)


def gerar_todas_figuras(
    models: dict[str, Pipeline],
    unconstrained_info: dict[str, Any],
    cv_results: dict[str, dict[str, Any]],
    test_results: dict[str, dict[str, Any]],
    xai_info: dict[str, Any],
    error_analysis: dict[str, Any],
    retraining_summary: dict[str, Any] | None,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    figures_dir: Path = FIGURES_DIR,
    limiar_info: dict[str, Any] | None = None,
    rf_limiar_test: dict[str, Any] | None = None,
) -> dict[str, Path]:
    """Gera todas as figuras limpas e de alta resolução para relatório e README."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.edgecolor": "#CCCCCC",
            "axes.linewidth": 0.8,
        }
    )
    geradas: dict[str, Path] = {}

    # Figura 1: Diagrama Arquitetural
    p1 = figures_dir / "fig1_arquitetura_fluxo.png"
    gerar_diagrama_arquitetura(p1)
    geradas["fig1_arquitetura_fluxo"] = p1

    # Figura 2: Comparação de Desempenho no Conjunto de Teste (legenda fora das barras!)
    p2 = figures_dir / "fig2_comparacao_modelos.png"
    metricas = ["accuracy", "precision", "recall", "f1", "roc_auc"]
    nomes_metricas = ["Accuracy", "Precision", "Recall (Crítico)", "F1-Score", "AUC-ROC"]
    modelos_ordem = ["Baseline (Dummy)", "Regressão Logística", "Random Forest"]
    cores = ["#90A4AE", "#2979FF", "#00BFA5"]

    fig, ax = plt.subplots(figsize=(10.5, 5.8))
    x = np.arange(len(metricas))
    largura = 0.25
    for idx, mod in enumerate(modelos_ordem):
        vals = [test_results[mod][m] for m in metricas]
        bars = ax.bar(x + (idx - 1) * largura, vals, largura, label=mod, color=cores[idx], edgecolor="white")
        for b in bars:
            h = b.get_height()
            ax.annotate(
                f"{h:.2f}",
                xy=(b.get_x() + b.get_width() / 2, h),
                xytext=(0, 4),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8.5,
                fontweight="bold",
                color="#263238",
            )
    ax.set_xticks(x)
    ax.set_xticklabels(nomes_metricas, fontweight="bold")
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Pontuação (0.0 a 1.0)", fontweight="bold")
    ax.set_title("Comparação de Desempenho no Conjunto de Teste Isolado (20%)", fontweight="bold", pad=38)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.10), ncol=3, frameon=True, facecolor="white")
    fig.tight_layout()
    fig.savefig(p2, dpi=200)
    plt.close(fig)
    geradas["fig2_comparacao_modelos"] = p2

    # Figura 3: Matrizes de Confusão lado a lado
    p3 = figures_dir / "fig3_matrizes_confusao.png"
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.4))
    for ax, mod in zip(axes, modelos_ordem):
        r = test_results[mod]
        cm = np.array([[r["tn"], r["fp"]], [r["fn"], r["tp"]]])
        ax.imshow(cm, cmap="Blues", vmin=0, vmax=max(r["tn"] + r["tp"], 200))
        labels = [
            [f"TN\n{r['tn']}", f"FP\n{r['fp']}"],
            [f"FN (Crítico)\n{r['fn']}", f"TP\n{r['tp']}"],
        ]
        for i in range(2):
            for j in range(2):
                txt_color = "white" if cm[i, j] > 110 else "#1E293B"
                ax.text(j, i, labels[i][j], ha="center", va="center", color=txt_color, fontweight="bold", fontsize=10.5)
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(["Prev: Normal (0)", "Prev: Falha (1)"], fontsize=9)
        ax.set_yticklabels(["Real: Normal (0)", "Real: Falha (1)"], fontsize=9)
        ax.set_title(mod, fontweight="bold", pad=8)
    fig.suptitle(f"Matrizes de Confusão no Conjunto de Teste Isolado (N = {len(y_test)})", fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(p3, dpi=200, bbox_inches="tight")
    plt.close(fig)
    geradas["fig3_matrizes_confusao"] = p3

    # Figura 4: Curvas ROC e Precision-Recall lado a lado
    p4 = figures_dir / "fig4_curvas_roc_pr.png"
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 4.8))
    estilos = {"Baseline (Dummy)": "--", "Regressão Logística": "-.", "Random Forest": "-"}
    for mod, cor in zip(modelos_ordem, cores):
        y_prob = test_results[mod]["y_prob"]
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        prec_c, rec_c, _ = precision_recall_curve(y_test, y_prob)
        ax1.plot(fpr, tpr, linestyle=estilos[mod], color=cor, lw=2.2, label=f"{mod} (AUC={test_results[mod]['roc_auc']:.3f})")
        ax2.plot(rec_c, prec_c, linestyle=estilos[mod], color=cor, lw=2.2, label=f"{mod} (AP={test_results[mod]['pr_auc']:.3f})")

    ax1.plot([0, 1], [0, 1], ":", color="#607D8B", label="Aleatório (0.500)")
    ax1.set_title("Curvas ROC Comparativas", fontweight="bold")
    ax1.set_xlabel("Taxa de Falsos Positivos (1 - Especificidade)")
    ax1.set_ylabel("Taxa de Verdadeiros Positivos (Recall)")
    ax1.grid(linestyle="--", alpha=0.4)
    ax1.legend(loc="lower right", fontsize=8.5)

    baseline_prev = float(y_test.mean())
    ax2.axhline(baseline_prev, linestyle=":", color="#607D8B", label=f"Prevalência ({baseline_prev:.3f})")
    ax2.set_title("Curvas Precision-Recall (Classes Desbalanceadas)", fontweight="bold")
    ax2.set_xlabel("Recall (Sensibilidade)")
    ax2.set_ylabel("Precision (Valor Preditivo Positivo)")
    ax2.grid(linestyle="--", alpha=0.4)
    ax2.legend(loc="lower left", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(p4, dpi=200)
    plt.close(fig)
    geradas["fig4_curvas_roc_pr"] = p4

    # Figura 5: Controlo de Sobreajustamento (Curva de Aprendizagem + Gap Treino vs CV)
    p5 = figures_dir / "fig5_curvas_aprendizagem_overfitting.png"
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.8))
    train_sizes, train_scores, val_scores = learning_curve(
        models["Random Forest"],
        X_train,
        y_train,
        cv=5,
        scoring="f1",
        train_sizes=np.linspace(0.2, 1.0, 6),
        n_jobs=1,
    )
    ax1.plot(train_sizes, train_scores.mean(axis=1), "o-", color="#1E88E5", label="F1 Treino (RF Afinada)")
    ax1.fill_between(
        train_sizes,
        train_scores.mean(axis=1) - train_scores.std(axis=1),
        train_scores.mean(axis=1) + train_scores.std(axis=1),
        alpha=0.15,
        color="#1E88E5",
    )
    ax1.plot(train_sizes, val_scores.mean(axis=1), "s-", color="#00BFA5", label="F1 Validação 5-Fold (RF Afinada)")
    ax1.fill_between(
        train_sizes,
        val_scores.mean(axis=1) - val_scores.std(axis=1),
        val_scores.mean(axis=1) + val_scores.std(axis=1),
        alpha=0.15,
        color="#00BFA5",
    )
    ax1.set_title("Curva de Aprendizagem — Random Forest Afinada", fontweight="bold")
    ax1.set_xlabel("Tamanho do Conjunto de Treino")
    ax1.set_ylabel("F1-Score")
    ax1.set_ylim(0.75, 1.03)
    ax1.grid(linestyle="--", alpha=0.4)
    ax1.legend(loc="lower right", fontsize=8.5)

    # Subplot 2: Comparação de Gap Treino vs CV (Controlo de Overfitting)
    comp_labels = ["Reg. Logística\n(Afinada)", "RF Sem Restrições\n(Risco Overfit)", "RF Afinada\n(Regularizada)"]
    train_f1s = [
        cv_results["Regressão Logística"]["train_f1_mean"],
        unconstrained_info["cv_metrics"]["train_f1_mean"],
        cv_results["Random Forest"]["train_f1_mean"],
    ]
    val_f1s = [
        cv_results["Regressão Logística"]["cv_f1_mean"],
        unconstrained_info["cv_metrics"]["cv_f1_mean"],
        cv_results["Random Forest"]["cv_f1_mean"],
    ]
    xb = np.arange(len(comp_labels))
    w = 0.34
    b1 = ax2.bar(xb - w / 2, train_f1s, w, label="F1 Treino (CV)", color="#5C6BC0")
    b2 = ax2.bar(xb + w / 2, val_f1s, w, label="F1 Validação (5-Fold)", color="#26A69A")
    for b in list(b1) + list(b2):
        ax2.annotate(
            f"{b.get_height():.3f}",
            xy=(b.get_x() + b.get_width() / 2, b.get_height()),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            fontsize=8.5,
            fontweight="bold",
        )
    ax2.set_xticks(xb)
    ax2.set_xticklabels(comp_labels, fontsize=9)
    ax2.set_ylim(0.70, 1.08)
    ax2.set_ylabel("F1-Score")
    ax2.set_title("Controlo de Sobreajustamento (Gap Treino vs. CV)", fontweight="bold")
    ax2.grid(axis="y", linestyle="--", alpha=0.4)
    ax2.legend(loc="lower right", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(p5, dpi=200)
    plt.close(fig)
    geradas["fig5_curvas_aprendizagem_overfitting"] = p5

    # Figura 6: XAI — Importância de Permutação vs Gini
    p6 = figures_dir / "fig6_xai_importancia.png"
    labels_legiveis = {
        "utilizacao_ram": "Utilização de RAM (%)",
        "freq_warnings_logs": "Frequência de Warnings",
        "carga_cpu": "Carga de CPU (%)",
        "codigo_log": "Código de Log",
        "hora_atualizacao": "Hora da Atualização",
        "dia_semana": "Dia da Semana",
    }
    perm_items = list(reversed(xai_info["permutation_importance"]))
    gini_map = {d["atributo"]: d["gini_importance"] for d in xai_info["gini_importance"]}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.8))
    nomes_y = [labels_legiveis.get(d["atributo"], d["atributo"]) for d in perm_items]
    perm_vals = [d["perm_mean"] for d in perm_items]
    perm_errs = [d["perm_std"] for d in perm_items]
    gini_vals = [gini_map[d["atributo"]] for d in perm_items]

    ax1.barh(nomes_y, perm_vals, xerr=perm_errs, color="#00BFA5", capsize=3)
    for i, v in enumerate(perm_vals):
        x_pos = max(v, 0.0) + perm_errs[i] + 0.008
        ax1.text(x_pos, i, f"{v:.3f}", va="center", fontsize=8.5, fontweight="bold")
    left_lim = min(0.0, min(v - e for v, e in zip(perm_vals, perm_errs)) - 0.01)
    ax1.axvline(0.0, color="#607D8B", linewidth=0.8, linestyle="--")
    ax1.set_xlim(left_lim, max(perm_vals) * 1.32 + 0.03)
    ax1.set_title("Importância por Permutação no Teste (Queda de F1)", fontweight="bold", fontsize=10.5)
    ax1.set_xlabel("Impacto Médio no F1-Score")
    ax1.grid(axis="x", linestyle="--", alpha=0.4)

    ax2.barh(nomes_y, gini_vals, color="#2979FF")
    for i, v in enumerate(gini_vals):
        ax2.text(v + 0.008, i, f"{v * 100:.1f}%", va="center", fontsize=8.5, fontweight="bold")
    ax2.set_xlim(0, max(gini_vals) * 1.25)
    ax2.set_title("Importância Relativa de Gini (Random Forest)", fontweight="bold", fontsize=10.5)
    ax2.set_xlabel("Contribuição Relativa Agregada")
    ax2.grid(axis="x", linestyle="--", alpha=0.4)

    fig.suptitle("Explicabilidade Global (XAI) — Fatores Determinantes na Previsão de Falhas", fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(p6, dpi=200, bbox_inches="tight")
    plt.close(fig)
    geradas["fig6_xai_importancia"] = p6

    # Figura 7: Análise de Erros (FN/FP) & Impacto do Retreinamento Human-in-the-Loop
    p7 = figures_dir / "fig7_analise_erros_e_retreino.png"
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.4, 4.6))

    cats_err = ["Falsos Negativos\n(Falhas não detetadas)", "Falsos Positivos\n(Falsos alarmes)"]
    lr_err = [error_analysis["Regressão Logística"]["n_fn"], error_analysis["Regressão Logística"]["n_fp"]]
    rf_err = [error_analysis["Random Forest"]["n_fn"], error_analysis["Random Forest"]["n_fp"]]
    xe = np.arange(2)
    b_lr = ax1.bar(xe - 0.18, lr_err, 0.34, label="Regressão Logística", color="#2979FF")
    b_rf = ax1.bar(xe + 0.18, rf_err, 0.34, label="Random Forest", color="#00BFA5")
    for b in list(b_lr) + list(b_rf):
        ax1.annotate(
            f"{int(b.get_height())}",
            xy=(b.get_x() + b.get_width() / 2, b.get_height()),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            fontweight="bold",
        )
    ax1.set_xticks(xe)
    ax1.set_xticklabels(cats_err)
    ax1.set_ylim(0, max(lr_err + rf_err) + 7)
    ax1.set_ylabel("Número de Erros (Teste N=300)")
    ax1.set_title("Análise de Erros: Reg. Logística vs. Random Forest", fontweight="bold", fontsize=10.5)
    ax1.grid(axis="y", linestyle="--", alpha=0.4)
    ax1.legend(loc="upper left")

    if retraining_summary:
        labels_rt = ["Cobertura Erros\nInéditos (512/618)", "Recall CV\n(5-Fold)", "F1-Score CV\n(5-Fold)"]
        antes = [
            retraining_summary["cobertura_novos_antes"],
            retraining_summary["recall_cv_antes"],
            retraining_summary["f1_cv_antes"],
        ]
        depois = [
            retraining_summary["cobertura_novos_depois"],
            retraining_summary["recall_cv_depois"],
            retraining_summary["f1_cv_depois"],
        ]
        xr = np.arange(3)
        ba = ax2.bar(xr - 0.18, antes, 0.34, label="Antes do Retreino", color="#90A4AE")
        bd = ax2.bar(xr + 0.18, depois, 0.34, label="Após Retreino Humano (HITL)", color="#00897B")
        for b in list(ba) + list(bd):
            ax2.annotate(
                f"{b.get_height():.2f}",
                xy=(b.get_x() + b.get_width() / 2, b.get_height()),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                fontweight="bold",
                fontsize=8.5,
            )
        ax2.set_xticks(xr)
        ax2.set_xticklabels(labels_rt, fontsize=9)
        ax2.set_ylim(0, 1.25)
        ax2.set_ylabel("Taxa / Pontuação (0.0 a 1.0)")
        ax2.set_title("Evolução após Ciclo de Retreinamento Humano", fontweight="bold", fontsize=10.5)
        ax2.grid(axis="y", linestyle="--", alpha=0.4)
        ax2.legend(loc="upper right", fontsize=8.5)

    fig.tight_layout()
    fig.savefig(p7, dpi=200)
    plt.close(fig)
    geradas["fig7_analise_erros_e_retreino"] = p7

    # Figura 8: Otimização de Limiar em CV (F2) e Impacto no Teste Isolado
    if limiar_info and rf_limiar_test:
        p8 = figures_dir / "fig8_limiar_cv_teste.png"
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.6))
        varr = limiar_info["varredura"]
        th_vals = [d["limiar"] for d in varr]
        rec_vals = [d["recall"] for d in varr]
        prec_vals = [d["precision"] for d in varr]
        f2_vals = [d["f2_prioridade_recall"] for d in varr]
        best_th = limiar_info["melhor_limiar_f2"]

        ax1.plot(th_vals, rec_vals, "o-", color="#00BFA5", lw=2.0, label="Recall (CV)")
        ax1.plot(th_vals, prec_vals, "s--", color="#2979FF", lw=2.0, label="Precision (CV)")
        ax1.plot(th_vals, f2_vals, "^-", color="#F57C00", lw=2.2, label="F2-Score (Prioridade Recall)")
        ax1.axvline(best_th, color="#C62828", linestyle=":", lw=1.8, label=f"Limiar Ótimo CV = {best_th:.2f}")
        ax1.set_title("Varredura de Limiar em 5-Fold CV (Treino OOF)", fontweight="bold", fontsize=10.5)
        ax1.set_xlabel("Limiar de Probabilidade de Falha")
        ax1.set_ylabel("Pontuação (0.0 a 1.0)")
        ax1.set_ylim(0.60, 0.96)
        ax1.grid(linestyle="--", alpha=0.4)
        ax1.legend(loc="lower left", fontsize=8.2)

        rf_def = test_results["Random Forest"]
        labels_cmp = ["Recall\n(Teste)", "Precision\n(Teste)", "F2-Score\n(Teste)", "Falsos Negativos\n(Normalizado /65)"]
        total_pos = max(rf_def["tp"] + rf_def["fn"], 1)
        vals_def = [rf_def["recall"], rf_def["precision"], rf_def["f2"], rf_def["fn"] / total_pos]
        vals_opt = [rf_limiar_test["recall"], rf_limiar_test["precision"], rf_limiar_test["f2"], rf_limiar_test["fn"] / total_pos]
        xc = np.arange(len(labels_cmp))
        b_def = ax2.bar(xc - 0.18, vals_def, 0.34, label="RF Padrão (0.50)", color="#90A4AE")
        b_opt = ax2.bar(xc + 0.18, vals_opt, 0.34, label=f"RF Limiar CV ({best_th:.2f})", color="#00897B")
        raw_labels_def = [f"{rf_def['recall']:.2f}", f"{rf_def['precision']:.2f}", f"{rf_def['f2']:.2f}", f"{rf_def['fn']} FN"]
        raw_labels_opt = [f"{rf_limiar_test['recall']:.2f}", f"{rf_limiar_test['precision']:.2f}", f"{rf_limiar_test['f2']:.2f}", f"{rf_limiar_test['fn']} FN"]
        for b, txt in zip(b_def, raw_labels_def):
            ax2.annotate(txt, xy=(b.get_x() + b.get_width() / 2, b.get_height()), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=8.3, fontweight="bold")
        for b, txt in zip(b_opt, raw_labels_opt):
            ax2.annotate(txt, xy=(b.get_x() + b.get_width() / 2, b.get_height()), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=8.3, fontweight="bold")
        ax2.set_xticks(xc)
        ax2.set_xticklabels(labels_cmp, fontsize=8.8)
        ax2.set_ylim(0, 1.12)
        ax2.set_ylabel("Taxa / Proporção")
        ax2.set_title("Impacto no Teste Isolado (0.50 vs. Limiar CV)", fontweight="bold", fontsize=10.5)
        ax2.grid(axis="y", linestyle="--", alpha=0.4)
        ax2.legend(loc="upper right", fontsize=8.2)

        fig.tight_layout()
        fig.savefig(p8, dpi=200)
        plt.close(fig)
        geradas["fig8_limiar_cv_teste"] = p8

    return geradas
