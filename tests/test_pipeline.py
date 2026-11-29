"""Suite de testes automatizados (pytest) para o sistema LogSentinel IA."""

from __future__ import annotations

from pathlib import Path

import pytest

from config.settings import FEATURE_COLUMNS, RANDOM_SEED, TARGET_COLUMN
from src.dataset_generator import gerar_dataset_historico, gerar_stream_producao
from src.evaluation import avaliar_em_teste, calcular_xai
from src.human_retraining import CicloRetreinoHumano
from src.knowledge_base import KnowledgeBase
from src.main import RESOLUCOES_HUMANAS_EXEMPLO
from src.modeling import treinar_e_afinar_modelos
from src.monitor_engine import LogMonitorAI
from src.preprocessing import auditar_dataset, carregar_e_dividir_dados


@pytest.fixture(scope="module")
def ambiente_treino(tmp_path_factory: pytest.TempPathFactory):
    tmp_dir = tmp_path_factory.mktemp("logsentinel_test")
    csv_path = tmp_dir / "logs_test.csv"
    df = gerar_dataset_historico(n_amostras=600, seed=RANDOM_SEED, output_path=csv_path)
    X_train, X_test, y_train, y_test, _ = carregar_e_dividir_dados(csv_path)
    treino_info = treinar_e_afinar_modelos(X_train, y_train, seed=RANDOM_SEED, n_splits=3)
    test_res = avaliar_em_teste(treino_info["models"], X_test, y_test)
    xai_info = calcular_xai(treino_info["models"], X_test, y_test, seed=RANDOM_SEED)
    return {
        "tmp_dir": tmp_dir,
        "csv_path": csv_path,
        "df": df,
        "treino_info": treino_info,
        "test_res": test_res,
        "xai_info": xai_info,
    }


def test_integridade_dataset(ambiente_treino) -> None:
    aud = auditar_dataset(ambiente_treino["df"], ambiente_treino["csv_path"])
    assert aud["n_registos"] == 600
    assert aud["n_nulos"] == 0
    assert 0.15 <= aud["proporcao_falhas"] <= 0.45
    assert aud["sha256"] is not None


def test_modelos_superam_baseline(ambiente_treino) -> None:
    res = ambiente_treino["test_res"]
    dummy = res["Baseline (Dummy)"]
    lr = res["Regressão Logística"]
    rf = res["Random Forest"]

    assert lr["f1"] > dummy["f1"] + 0.30
    assert rf["f1"] > dummy["f1"] + 0.30
    assert rf["roc_auc"] > 0.90
    assert rf["recall"] >= 0.80


def test_controlo_sobreajustamento(ambiente_treino) -> None:
    rf_tuned_gap = ambiente_treino["treino_info"]["cv_results"]["Random Forest"]["overfitting_gap_f1"]
    rf_unconstrained_gap = ambiente_treino["treino_info"]["unconstrained_rf"]["cv_metrics"]["overfitting_gap_f1"]
    # A Random Forest regularizada não deve ter gap superior à versão sem restrições (ou mantém gap reduzido)
    assert rf_tuned_gap <= max(rf_unconstrained_gap, 0.08)


def test_motor_continuo_e_ciclo_retreino_hitl(ambiente_treino) -> None:
    tmp_dir: Path = ambiente_treino["tmp_dir"]
    kb = KnowledgeBase(tmp_dir / "kb.json")
    kb.reset_inicial()

    queue_path = tmp_dir / "unknown.jsonl"
    audit_path = tmp_dir / "audit.jsonl"
    resolved_path = tmp_dir / "resolved.csv"

    monitor = LogMonitorAI(
        model=ambiente_treino["treino_info"]["models"]["Random Forest"],
        knowledge_base=kb,
        xai_info=ambiente_treino["xai_info"],
        unknown_logs_path=queue_path,
        audit_log_path=audit_path,
    )
    stream = gerar_stream_producao()

    # 1. Evento normal (100)
    res_normal = monitor.processar_evento(stream[0])
    assert res_normal["acao"] == "OPERACAO_NORMAL_MONITORIZADA"
    assert res_normal["notificacao_utilizador_final"] is None

    # 2. Erro conhecido (204) -> envia solução diretamente ao utilizador final
    res_conhecido = monitor.processar_evento(stream[1])
    assert res_conhecido["acao"] == "SOLUCAO_ENVIADA_UTILIZADOR_FINAL"
    assert "bruno.costa@empresa.pt" in res_conhecido["notificacao_utilizador_final"]
    assert "Solução recomendada" in res_conhecido["notificacao_utilizador_final"]

    # 3. Erros desconhecidos (512 e 618) -> guardados para humanos
    res_512 = monitor.processar_evento(stream[3])
    res_618 = monitor.processar_evento(stream[4])
    assert res_512["acao"] == "ESCALADO_HUMANO_LOG_GUARDADO"
    assert res_618["acao"] == "ESCALADO_HUMANO_LOG_GUARDADO"

    ciclo = CicloRetreinoHumano(
        knowledge_base=kb,
        unknown_logs_path=queue_path,
        human_resolved_path=resolved_path,
    )
    assert len(ciclo.ler_fila_pendentes()) == 2

    # 4. Retreinamento após análise humana
    rt = ciclo.executar_ciclo_retreino(
        df_historico=ambiente_treino["df"],
        resolucoes_humanas=RESOLUCOES_HUMANAS_EXEMPLO,
        best_rf_params=ambiente_treino["treino_info"]["best_params"]["Random Forest"],
    )
    assert rt["aprovado_quality_gate"] is True
    assert "512" in rt["codigos_aprendidos"]
    assert kb.erro_conhecido("512")

    # 5. Reincidência do código 512 após retreino -> agora notifica o utilizador final com solução!
    monitor.atualizar_modelo(rt["modelo_retreinado"])
    res_512_pos = monitor.processar_evento(stream[3])
    assert res_512_pos["acao"] == "SOLUCAO_ENVIADA_UTILIZADOR_FINAL"
    assert "Certificado" in res_512_pos["notificacao_utilizador_final"]


def test_protecao_contra_envenenamento() -> None:
    registo_corrompido = {
        "hora_atualizacao": 12,
        "dia_semana": 2,
        "utilizacao_ram": 999.0,  # Impossível
        "carga_cpu": 40.0,
        "freq_warnings_logs": 3,
        "codigo_log": "512",
        TARGET_COLUMN: 1,
    }
    with pytest.raises(ValueError, match="RAM"):
        CicloRetreinoHumano.validar_registo_contra_envenenamento(registo_corrompido)
