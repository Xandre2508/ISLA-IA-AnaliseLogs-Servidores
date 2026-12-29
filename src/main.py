"""Ponto de entrada principal (`python -m src.main`) do projeto LogSentinel IA."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib

# DE ONDE VÊM: `config/settings.py` centraliza caminhos de ficheiros e a seed=42
from config.settings import (
    AUDIT_LOG_PATH,
    BASE_DIR,
    BEST_MODEL_PATH,
    DATASET_PATH,
    FIGURES_DIR,
    KNOWLEDGE_BASE_PATH,
    METRICS_DIR,
    MODELS_DIR,
    RANDOM_SEED,
)

# DE ONDE VEM cada componente: cada etapa do pipeline vive num módulo especializado em `src/`
from src.dataset_generator import gerar_dataset_historico, gerar_stream_producao
from src.evaluation import (
    analisar_erros,
    avaliar_com_limiar_cv,
    avaliar_em_teste,
    calcular_xai,
    gerar_todas_figuras,
    otimizar_limiar_cv,
)
from src.human_retraining import CicloRetreinoHumano
from src.knowledge_base import KnowledgeBase
from src.modeling import treinar_e_afinar_modelos
from src.monitor_engine import LogMonitorAI
from src.preprocessing import auditar_dataset, carregar_e_dividir_dados

# O QUE FAZ: Simula respostas reais da equipa técnica aos erros inéditos 512, 618 e 999
# PORQUÊ: Permite reproduzir de forma determinística todo o ciclo Human-in-the-Loop (HITL)
RESOLUCOES_HUMANAS_EXEMPLO: dict[str, dict[str, Any]] = {
    "512": {
        "estado_confirmado": 1,
        "titulo": "Falha de Handshake TLS / Certificado Expirado na API Interna",
        "severidade": "CRÍTICA",
        "causa_raiz": "Certificado mTLS do serviço interno expirou após rotação automática incompleta.",
        "mensagem_utilizador_final": (
            "Identificámos uma falha de segurança/certificado TLS (Código 512) aprendida recentemente "
            "pela nossa equipa técnica. Siga estes passos para restabelecer o acesso:"
        ),
        "passos_solucao": [
            "1. Executar 'Atualizar Certificados Corporativos' no cliente ou reiniciar a sessão VPN.",
            "2. Limpar a cache de tokens de autenticação da aplicação.",
            "3. Caso o erro persista após 1 minuto, reabrir a aplicação em modo de sincronização segura.",
        ],
    },
    "618": {
        "estado_confirmado": 1,
        "titulo": "Saturação Crítica de Fila de Escrita em Disco NVMe",
        "severidade": "ALTA",
        "causa_raiz": "Operações concorrentes de indexação e backup noturno saturaram o barramento I/O.",
        "mensagem_utilizador_final": (
            "Detetámos um bloqueio de escrita em disco (Código 618), agora já catalogado no nosso sistema. "
            "Aplique as instruções abaixo para evitar lentidão ou falhas:"
        ),
        "passos_solucao": [
            "1. Pausar temporariamente transferências ou exportações de ficheiros pesados.",
            "2. Aguardar 60 segundos pela conclusão automática da fila de I/O.",
            "3. Validar que o estado do armazenamento regressou ao normal antes de gravar novos relatórios.",
        ],
    },
    "999": {
        "estado_confirmado": 0,
        "titulo": "Flutuação Transitória de Telemetria (Falso Alarme Catalogado)",
        "severidade": "BAIXA",
        "causa_raiz": "Pico momentâneo de telemetria sem impacto funcional nos serviços de produção.",
        "mensagem_utilizador_final": (
            "O evento registado (Código 999) foi validado como flutuação transitória sem risco operacional."
        ),
        "passos_solucao": [],
    },
}


def executar_pipeline_completo(gerar_figuras: bool = False) -> dict[str, Any]:
    """Orquestra ponta-a-ponta dados, treino CV, teste isolado, XAI, motor e HITL."""
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    if gerar_figuras:
        FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    if AUDIT_LOG_PATH.exists():
        AUDIT_LOG_PATH.unlink()

    # PASSO 1: Gera dataset histórico (`df`, N=1500) e calcula integridade/hash SHA-256 (`auditoria`)
    # DE ONDE VÊM: `src/dataset_generator.py` e `src/preprocessing.py`
    df = gerar_dataset_historico(n_amostras=1500, seed=RANDOM_SEED, output_path=DATASET_PATH)
    auditoria = auditar_dataset(df, source_path=DATASET_PATH)

    # PASSO 2: Separa 80% Treino (`X_train`, `y_train`) e 20% Teste selado (`X_test`, `y_test`)
    # PORQUÊ: O teste isolado (300 registos) nunca entra na afinação para evitar data leakage
    X_train, X_test, y_train, y_test, _ = carregar_e_dividir_dados(DATASET_PATH)

    # PASSO 3: Treina e afina Dummy, Regressão Logística e Random Forest em 5-Fold CV (`treino_info`)
    # DE ONDE VEM: `src/modeling.py` -> devolve melhores pipelines (`models`) e métricas CV (`cv_results`)
    treino_info = treinar_e_afinar_modelos(X_train, y_train, seed=RANDOM_SEED)
    models = treino_info["models"]
    cv_results = treino_info["cv_results"]

    # PASSO 4: Avalia uma única vez no teste isolado (`test_results_raw`) com corte padrão 0.50
    # DE ONDE VEM: `src/evaluation.py` -> `avaliar_em_teste()`
    test_results_raw = avaliar_em_teste(models, X_test, y_test)
    test_results_json = {
        k: {m: v for m, v in vals.items() if m not in ("y_pred", "y_prob")}
        for k, vals in test_results_raw.items()
    }

    # PASSO 5: Encontra o limiar ótimo (`limiar_info`, 0.30) apenas em CV via F2 e valida no teste
    # PORQUÊ: Baixar o corte de 0.50 para 0.30 reduz falhas omitidas (FN: 16 -> 13) sem espreitar o teste
    limiar_info = otimizar_limiar_cv(models["Random Forest"], X_train, y_train, treino_info["cv"])
    rf_limiar_test_raw = avaliar_com_limiar_cv(
        models["Random Forest"], X_test, y_test, limiar_info["melhor_limiar_f2"]
    )
    rf_limiar_test_json = {k: v for k, v in rf_limiar_test_raw.items() if k not in ("y_pred", "y_prob")}

    # PASSO 6: Analisa erros residuais (`error_analysis`) e gera pesos XAI globais (`xai_info`)
    error_analysis = analisar_erros(models, X_test, y_test)
    xai_info = calcular_xai(models, X_test, y_test, seed=RANDOM_SEED)

    # PASSO 7: Inicia a Base de Conhecimento (`kb`) + Motor Contínuo (`monitor`) e lê 6 logs simulados
    kb = KnowledgeBase(KNOWLEDGE_BASE_PATH)
    kb.reset_inicial()
    monitor = LogMonitorAI(
        model=models["Random Forest"],
        knowledge_base=kb,
        xai_info=xai_info,
        limiar_decisao=limiar_info["melhor_limiar_f2"],
    )
    monitor.limpar_fila_desconhecidos()
    stream_producao = gerar_stream_producao()
    decisoes_fase1 = monitor.executar_monitorizacao_continua(stream_producao)

    # PASSO 8: Executa análise humana HITL sobre os desconhecidos (512, 618, 999) + Quality Gate
    # DE ONDE VEM: `src/human_retraining.py` -> junta `df` + novos exemplos validados
    ciclo_hitl = CicloRetreinoHumano(knowledge_base=kb)
    retreino_res = ciclo_hitl.executar_ciclo_retreino(
        df_historico=df,
        resolucoes_humanas=RESOLUCOES_HUMANAS_EXEMPLO,
        best_rf_params=treino_info["best_params"]["Random Forest"],
        seed=RANDOM_SEED,
    )
    if retreino_res["aprovado_quality_gate"]:
        monitor.atualizar_modelo(retreino_res["modelo_retreinado"])
    joblib.dump(monitor.model, BEST_MODEL_PATH)

    # Testa reincidência do código 512 agora que foi aprendido pela engenharia
    evento_512_repetido = {**stream_producao[3], "evento_id": "LIVE-2026-204-RECORRENTE"}
    decisao_pos_retreino = monitor.processar_evento(evento_512_repetido)

    # PASSO 9: Geração de figuras desativada por omissão (ativável com `gerar_figuras=True`)
    retreino_metrics = {k: v for k, v in retreino_res.items() if k != "modelo_retreinado"}
    figuras: dict[str, Path] = {}
    if gerar_figuras:
        figuras = gerar_todas_figuras(
            models=models,
            unconstrained_info=treino_info["unconstrained_rf"],
            cv_results=cv_results,
            test_results=test_results_raw,
            xai_info=xai_info,
            error_analysis=error_analysis,
            retraining_summary=retreino_metrics,
            X_train=X_train,
            y_train=y_train,
            X_test=X_test,
            y_test=y_test,
            figures_dir=FIGURES_DIR,
            limiar_info=limiar_info,
            rf_limiar_test=rf_limiar_test_raw,
        )

    # PASSO 10: Grava o sumário completo em JSON (`outputs/metrics/experiment_summary.json`)
    relatorio_metricas = {
        "auditoria_dataset": auditoria,
        "melhores_hiperparametros": treino_info["best_params"],
        "validacao_cruzada_5fold": cv_results,
        "overfitting_rf_sem_restricoes": {
            k: v
            for k, v in treino_info["unconstrained_rf"]["cv_metrics"].items()
            if k in (
                "train_f1_mean",
                "cv_f1_mean",
                "overfitting_gap_f1",
                "train_accuracy_mean",
                "cv_accuracy_mean",
                "overfitting_gap_acc",
            )
        },
        "teste_isolado_20pct": test_results_json,
        "teste_isolado_limiar_otimizado": rf_limiar_test_json,
        "otimizacao_limiar_cv": limiar_info,
        "analise_erros": error_analysis,
        "xai": xai_info,
        "decisoes_monitor_fase1": decisoes_fase1,
        "retreinamento_hitl": retreino_metrics,
        "decisao_512_pos_retreino": decisao_pos_retreino,
        "figuras_geradas": {
            k: str(Path(v).resolve().relative_to(BASE_DIR.resolve()).as_posix())
            for k, v in figuras.items()
        },
    }
    (METRICS_DIR / "experiment_summary.json").write_text(
        json.dumps(relatorio_metricas, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return relatorio_metricas


def main() -> None:
    """Executa o pipeline completo e imprime o resumo das métricas e decisões no terminal."""
    res = executar_pipeline_completo()
    aud = res["auditoria_dataset"]
    print("=" * 72)
    print("LOGSENTINEL IA — SUMÁRIO DE EXECUÇÃO REPRODUTÍVEL")
    print("=" * 72)
    print(f"Dataset: N={aud['n_registos']} | Nulos={aud['n_nulos']} | Falhas={aud['proporcao_falhas']*100:.1f}%")
    print(f"SHA-256 dataset: {aud['sha256'][:16]}...")

    print("\n--- Resultados Teste Isolado (20%) ---")
    for mod, m in res["teste_isolado_20pct"].items():
        print(
            f"  {mod:20s} | Acc={m['accuracy']:.4f} | Prec={m['precision']:.4f} | "
            f"Rec={m['recall']:.4f} | F1={m['f1']:.4f} | ROC-AUC={m['roc_auc']:.4f} | "
            f"FN={m['fn']} FP={m['fp']}"
        )
    opt = res["teste_isolado_limiar_otimizado"]
    print(
        f"  {'RF (Limiar CV ' + str(opt['limiar_aplicado']) + ')':20s} | Acc={opt['accuracy']:.4f} | "
        f"Prec={opt['precision']:.4f} | Rec={opt['recall']:.4f} | F1={opt['f1']:.4f} | "
        f"F2={opt['f2']:.4f} | FN={opt['fn']} FP={opt['fp']}"
    )

    print("\n--- Controlo de Sobreajustamento (Gap F1 Treino - CV) ---")
    print(
        f"  RF Sem Restrições: gap={res['overfitting_rf_sem_restricoes']['overfitting_gap_f1']:.4f} | "
        f"RF Afinada: gap={res['validacao_cruzada_5fold']['Random Forest']['overfitting_gap_f1']:.4f}"
    )

    print("\n--- Motor Contínuo (Antes vs. Após Retreinamento HITL) ---")
    for d in res["decisoes_monitor_fase1"]:
        print(f"  {d['evento_id']} (cod={d['codigo_log']}, p={d['prob_falha']:.2f}) -> {d['acao']}")
    rt = res["retreinamento_hitl"]
    print(
        f"\nRetreinamento HITL: +{rt['n_registos_adicionados_treino']} registos | "
        f"Novos códigos aprendidos: {rt['codigos_aprendidos']} | "
        f"Recall CV: {rt['recall_cv_antes']:.4f} -> {rt['recall_cv_depois']:.4f} | "
        f"Cobertura códigos inéditos: {rt['cobertura_novos_antes']:.0%} -> {rt['cobertura_novos_depois']:.0%}"
    )
    d_pos = res["decisao_512_pos_retreino"]
    print(f"Reincidência código 512 após treino -> {d_pos['acao']} (p={d_pos['prob_falha']:.2f})")


if __name__ == "__main__":
    main()
