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

import subprocess
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, learning_curve
from sklearn.pipeline import Pipeline

from config.settings import FEATURE_COLUMNS, FIGURES_DIR, RANDOM_SEED


def avaliar_em_teste(
    models: dict[str, Pipeline],
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> dict[str, dict[str, Any]]:
    """Avalia todos os modelos no conjunto de teste isolado."""
    resultados: dict[str, dict[str, Any]] = {}
    for nome, pipe in models.items():
        y_pred = pipe.predict(X_test)
        y_prob = pipe.predict_proba(X_test)[:, 1]
        tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()
        resultados[nome] = {
            "accuracy": float(accuracy_score(y_test, y_pred)),
            "precision": float(precision_score(y_test, y_pred, zero_division=0)),
            "recall": float(recall_score(y_test, y_pred, zero_division=0)),
            "f1": float(f1_score(y_test, y_pred, zero_division=0)),
            "roc_auc": float(roc_auc_score(y_test, y_prob)),
            "pr_auc": float(average_precision_score(y_test, y_prob)),
            "tp": int(tp),
            "fn": int(fn),
            "fp": int(fp),
            "tn": int(tn),
            "y_pred": y_pred,
            "y_prob": y_prob,
        }
    return resultados


def otimizar_limiar_cv(
    pipeline: Pipeline,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    cv: StratifiedKFold,
) -> dict[str, Any]:
    """Determina o limiar ótimo usando probabilidades out-of-fold apenas no treino."""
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
        # F2-score atribui maior peso ao Recall (minimizar falsos negativos críticos)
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


def explicar_evento_local(evento: dict[str, Any], xai_info: dict[str, Any]) -> list[str]:
    """Gera explicação legível por humanos (XAI local) para um evento específico de log."""
    razoes: list[str] = []
    ram = float(evento["utilizacao_ram"])
    cpu = float(evento["carga_cpu"])
    warn = int(evento["freq_warnings_logs"])
    hora = int(evento["hora_atualizacao"])
    cod = str(evento["codigo_log"])

    if ram >= 80.0:
        razoes.append(f"Utilização de RAM crítica ({ram:.1f}%)")
    elif ram >= 70.0:
        razoes.append(f"Utilização de RAM elevada ({ram:.1f}%)")
    if warn >= 10:
        razoes.append(f"Pico anómalo de warnings ({warn} avisos/15min)")
    if cpu >= 75.0:
        razoes.append(f"Sobrecarga de CPU ({cpu:.1f}%)")
    if hora <= 5 or hora >= 22:
        razoes.append(f"Janela fora de horário laboral ({hora:02d}h00)")
    if cod != "100":
        razoes.append(f"Código de evento de falha/anomalia ({cod})")

    if not razoes:
        top_feat = xai_info["permutation_importance"][0]["atributo"]
        razoes.append(f"Perfil combinado de telemetria dentro dos limites (principal peso global: {top_feat})")
    return razoes


def gerar_diagrama_arquitetura(output_path: Path) -> None:
    """Gera diagrama arquitetural e de fluxo contínuo em PNG usando Graphviz DOT."""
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
    dot_path = output_path.with_suffix(".dot")
    dot_path.write_text(dot_source, encoding="utf-8")
    subprocess.run(
        ["dot", "-Tpng", "-Gdpi=200", str(dot_path), "-o", str(output_path)],
        check=True,
    )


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
        ax1.text(v + max(perm_errs) + 0.005, i, f"{v:.3f}", va="center", fontsize=8.5, fontweight="bold")
    ax1.set_xlim(0, max(perm_vals) * 1.32 + 0.03)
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

    return geradas
