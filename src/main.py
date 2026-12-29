"""Ponto de entrada principal (`python -m src.main`) do projeto LogSentinel IA."""

from __future__ import annotations

import json
from typing import Any

import joblib

# De onde vêm: `config/settings.py` centraliza todos os caminhos de ficheiros e `RANDOM_SEED = 42`
from config.settings import (
    AUDIT_LOG_PATH,
    BEST_MODEL_PATH,
    DATASET_PATH,
    KNOWLEDGE_BASE_PATH,
    METRICS_DIR,
    MODELS_DIR,
    RANDOM_SEED,
)

# De onde vêm as peças: cada etapa do pipeline vive no seu próprio ficheiro em `src/`
from src.dataset_generator import gerar_dataset_historico, gerar_stream_producao
from src.evaluation import (
    analisar_erros,
    avaliar_com_limiar_cv,
    avaliar_em_teste,
    calcular_xai,
    otimizar_limiar_cv,
)
from src.human_retraining import CicloRetreinoHumano
from src.knowledge_base import KnowledgeBase
from src.modeling import treinar_e_afinar_modelos
from src.monitor_engine import LogMonitorAI
from src.preprocessing import auditar_dataset, carregar_e_dividir_dados

# O que faz: Simula respostas reais da equipa de engenharia para os 3 códigos desconhecidos do stream
# Porquê: Permite executar automaticamente todo o ciclo HITL e reproduzir exatamente os números do relatório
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
        "estado_confirmado": 0,  # Engenheiro confirmou que era apenas falso alarme (estado 0 = Normal)
        "titulo": "Flutuação Transitória de Telemetria (Falso Alarme Catalogado)",
        "severidade": "BAIXA",
        "causa_raiz": "Pico momentâneo de telemetria sem impacto funcional nos serviços de produção.",
        "mensagem_utilizador_final": (
            "O evento registado (Código 999) foi validado como flutuação transitória sem risco operacional."
        ),
        "passos_solucao": [],
    },
}


def executar_pipeline_completo() -> dict[str, Any]:
    """Orquestra ponta-a-ponta dados, treino CV, teste isolado, XAI, motor contínuo e HITL."""
    # Prepara pastas de métricas/modelos e limpa auditoria antiga para começar limpo
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    if AUDIT_LOG_PATH.exists():
        AUDIT_LOG_PATH.unlink()

    # PASSO 1: Gera `logs_servidor.csv` (`df`, N=1500) e calcula integridade/SHA-256 (`auditoria`)
    # De onde vêm: `gerar_dataset_historico` (`src/dataset_generator.py`) e `auditar_dataset` (`src/preprocessing.py`)
    df = gerar_dataset_historico(n_amostras=1500, seed=RANDOM_SEED, output_path=DATASET_PATH)
    auditoria = auditar_dataset(df, source_path=DATASET_PATH)

    # PASSO 2: Divide `logs_servidor.csv` em 80% Treino (`X_train`, `y_train`) e 20% Teste selado (`X_test`, `y_test`)
    # Porquê: Os 300 registos de teste ficam fechados até ao Passo 4 para garantir zero data leakage
    X_train, X_test, y_train, y_test, _ = carregar_e_dividir_dados(DATASET_PATH)

    # PASSO 3: Treina Baseline e afina Regressão Logística + Random Forest em 5-Fold CV (`treino_info`)
    # De onde vem: `src/modeling.py` devolve melhores pipelines (`models`) e métricas CV (`cv_results`)
    treino_info = treinar_e_afinar_modelos(X_train, y_train, seed=RANDOM_SEED)
    models = treino_info["models"]
    cv_results = treino_info["cv_results"]

    # PASSO 4: Avalia uma única vez os 3 modelos nos 300 registos de teste (corte padrão 0.50)
    # De onde vem: `avaliar_em_teste` (`src/evaluation.py`)
    test_results_raw = avaliar_em_teste(models, X_test, y_test)
    # Remove arrays NumPy (`y_pred`, `y_prob`) para conseguir gravar o resumo em ficheiro JSON
    test_results_json = {
        k: {m: v for m, v in vals.items() if m not in ("y_pred", "y_prob")}
        for k, vals in test_results_raw.items()
    }

    # PASSO 5: Encontra o limiar ótimo (`limiar_info` = 0.30) apenas em CV via F2 e aplica ao teste
    # Porquê: Baixar o corte de 0.50 para 0.30 apanha mais falhas críticas (Recall sobe para 80%, FN baixa para 13)
    limiar_info = otimizar_limiar_cv(models["Random Forest"], X_train, y_train, treino_info["cv"])
    rf_limiar_test_raw = avaliar_com_limiar_cv(
        models["Random Forest"], X_test, y_test, limiar_info["melhor_limiar_f2"]
    )
    rf_limiar_test_json = {k: v for k, v in rf_limiar_test_raw.items() if k not in ("y_pred", "y_prob")}

    # PASSO 6: Analisa erros residuais FN/FP (`error_analysis`) e calcula pesos XAI (`xai_info`)
    error_analysis = analisar_erros(models, X_test, y_test)
    xai_info = calcular_xai(models, X_test, y_test, seed=RANDOM_SEED)

    # PASSO 7: Inicia a KB nos 3 códigos base (`kb`), cria o monitor (`LogMonitorAI`) e processa 6 eventos ao vivo
    # De onde vem `stream_producao`: `gerar_stream_producao()` em `src/dataset_generator.py`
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

    # PASSO 8: Executa análise humana HITL sobre os desconhecidos guardados (512, 618, 999)
    # De onde vem: `CicloRetreinoHumano` (`src/human_retraining.py`) junta `df` + novos exemplos validados
    ciclo_hitl = CicloRetreinoHumano(knowledge_base=kb)
    retreino_res = ciclo_hitl.executar_ciclo_retreino(
        df_historico=df,
        resolucoes_humanas=RESOLUCOES_HUMANAS_EXEMPLO,
        best_rf_params=treino_info["best_params"]["Random Forest"],
        seed=RANDOM_SEED,
    )
    # Só promove o novo modelo em memória e grava em disco se passar no Quality Gate
    if retreino_res["aprovado_quality_gate"]:
        monitor.atualizar_modelo(retreino_res["modelo_retreinado"])
    joblib.dump(monitor.model, BEST_MODEL_PATH)

    # Prova ao vivo: re-submete o código 512 (agora aprendido na KB e no modelo!)
    evento_512_repetido = {**stream_producao[3], "evento_id": "LIVE-2026-204-RECORRENTE"}
    decisao_pos_retreino = monitor.processar_evento(evento_512_repetido)

    # PASSO 9: Grava todas as métricas e auditorias em `outputs/metrics/experiment_summary.json`
    retreino_metrics = {k: v for k, v in retreino_res.items() if k != "modelo_retreinado"}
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
    }
    (METRICS_DIR / "experiment_summary.json").write_text(
        json.dumps(relatorio_metricas, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return relatorio_metricas


def main() -> None:
    """Executa todo o pipeline e imprime o resumo final no terminal."""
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
