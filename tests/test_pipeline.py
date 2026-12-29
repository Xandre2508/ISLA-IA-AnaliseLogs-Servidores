"""Suite de testes automatizados (pytest) para validar todo o sistema LogSentinel IA."""

from __future__ import annotations

from pathlib import Path

import pytest

# De onde vêm: constantes de `config/settings.py` e funções/classes principais de `src/`
from config.settings import RANDOM_SEED, TARGET_COLUMN
from src.dataset_generator import gerar_dataset_historico, gerar_stream_producao
from src.evaluation import (
    avaliar_com_limiar_cv,
    avaliar_em_teste,
    calcular_xai,
    explicar_evento_local,
)
from src.human_retraining import CicloRetreinoHumano
from src.knowledge_base import KnowledgeBase
from src.main import RESOLUCOES_HUMANAS_EXEMPLO
from src.modeling import treinar_e_afinar_modelos
from src.monitor_engine import LogMonitorAI
from src.preprocessing import auditar_dataset, carregar_e_dividir_dados, criar_preprocessador


@pytest.fixture(scope="module")
def ambiente_treino(tmp_path_factory: pytest.TempPathFactory):
    """Fixture partilhada: gera mini-dataset em pasta temporária (600 linhas) e treina 1 vez para todos os testes."""
    # Porquê `tmp_path_factory`: Não suja os ficheiros reais em `data/` ou `outputs/` ao correr os testes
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
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "treino_info": treino_info,
        "test_res": test_res,
        "xai_info": xai_info,
    }


def test_integridade_dataset(ambiente_treino) -> None:
    """Prova que os dados têm 0 nulos, limites físicos válidos, proporção realista e SHA-256."""
    aud = auditar_dataset(ambiente_treino["df"], ambiente_treino["csv_path"])
    assert aud["n_registos"] == 600
    assert aud["n_nulos"] == 0
    assert aud["limites_fisicos_validos"] is True
    assert 0.15 <= aud["proporcao_falhas"] <= 0.45
    assert aud["sha256"] is not None


def test_modelos_superam_baseline(ambiente_treino) -> None:
    """Prova a Hipótese H1: Regressão Logística e Random Forest superam largamente a Baseline Dummy."""
    res = ambiente_treino["test_res"]
    dummy = res["Baseline (Dummy)"]
    lr = res["Regressão Logística"]
    rf = res["Random Forest"]

    assert lr["f1"] > dummy["f1"] + 0.30
    assert rf["f1"] > dummy["f1"] + 0.30
    assert rf["roc_auc"] > 0.90
    assert rf["recall"] >= 0.80


def test_controlo_sobreajustamento(ambiente_treino) -> None:
    """Prova a QI 2: a regularização mantém o desvio Treino–CV da Random Forest controlado."""
    rf_tuned_gap = ambiente_treino["treino_info"]["cv_results"]["Random Forest"]["overfitting_gap_f1"]
    rf_unconstrained_gap = ambiente_treino["treino_info"]["unconstrained_rf"]["cv_metrics"]["overfitting_gap_f1"]
    assert rf_tuned_gap <= max(rf_unconstrained_gap, 0.08)


def test_motor_continuo_e_ciclo_retreino_hitl(ambiente_treino) -> None:
    """Testa todo o fluxo operacional: Normal -> Conhecido -> Inédito -> Retreino HITL -> Reincidência."""
    tmp_dir: Path = ambiente_treino["tmp_dir"]
    kb = KnowledgeBase(tmp_dir / "kb.json")
    kb.reset_inicial()  # Começa só com os 3 códigos base (204, 307, 409)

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

    # 1. Evento normal (código 100) -> apenas audita sem incomodar o utilizador
    res_normal = monitor.processar_evento(stream[0])
    assert res_normal["acao"] == "OPERACAO_NORMAL_MONITORIZADA"
    assert res_normal["notificacao_utilizador_final"] is None

    # 2. Erro conhecido (código 204) -> envia solução diretamente ao utilizador final
    res_conhecido = monitor.processar_evento(stream[1])
    assert res_conhecido["acao"] == "SOLUCAO_ENVIADA_UTILIZADOR_FINAL"
    assert "bruno.costa@empresa.pt" in res_conhecido["notificacao_utilizador_final"]
    assert "Solução recomendada" in res_conhecido["notificacao_utilizador_final"]

    # 3. Erros desconhecidos (512 e 618) -> não inventa solução; guarda na fila para humanos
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

    # 4. Retreinamento após análise humana + verificação do Quality Gate
    rt = ciclo.executar_ciclo_retreino(
        df_historico=ambiente_treino["df"],
        resolucoes_humanas=RESOLUCOES_HUMANAS_EXEMPLO,
        best_rf_params=ambiente_treino["treino_info"]["best_params"]["Random Forest"],
    )
    assert rt["aprovado_quality_gate"] is True
    assert "512" in rt["codigos_aprendidos"]
    assert kb.erro_conhecido("512")

    # 5. Reincidência do código 512 após retreino -> agora envia logo a solução TLS ao utilizador!
    monitor.atualizar_modelo(rt["modelo_retreinado"])
    res_512_pos = monitor.processar_evento(stream[3])
    assert res_512_pos["acao"] == "SOLUCAO_ENVIADA_UTILIZADOR_FINAL"
    assert "Certificado" in res_512_pos["notificacao_utilizador_final"]


# 5 testes parametrizados que provam bloqueio a ataques de Data Poisoning antes do retreino
@pytest.mark.parametrize(
    "campo,valor,match_msg",
    [
        ("utilizacao_ram", 999.0, "RAM"),       # RAM acima de 100% -> bloqueado
        ("carga_cpu", -5.0, "CPU"),             # CPU negativa -> bloqueado
        ("freq_warnings_logs", 500, "warnings"), # Pico impossível -> bloqueado
        ("hora_atualizacao", 25, "temporais"),  # Hora >= 24 -> bloqueado
        (TARGET_COLUMN, 2, "Rótulo"),           # Rótulo fora de {0, 1} -> bloqueado
    ],
)
def test_protecao_contra_envenenamento(campo: str, valor: float | int, match_msg: str) -> None:
    """Garante que `validar_registo_contra_envenenamento()` lança ValueError perante dados corrompidos."""
    registo_corrompido = {
        "hora_atualizacao": 12,
        "dia_semana": 2,
        "utilizacao_ram": 50.0,
        "carga_cpu": 40.0,
        "freq_warnings_logs": 3,
        "codigo_log": "512",
        TARGET_COLUMN: 1,
    }
    registo_corrompido[campo] = valor
    with pytest.raises(ValueError, match=match_msg):
        CicloRetreinoHumano.validar_registo_contra_envenenamento(registo_corrompido)


def test_determinismo_dataset_e_retreino(tmp_path: Path, ambiente_treino) -> None:
    """Prova reprodutibilidade: mesma seed gera sempre exatamente o mesmo SHA-256 e variações idênticas."""
    csv_a = tmp_path / "a.csv"
    csv_b = tmp_path / "b.csv"
    df_a = gerar_dataset_historico(n_amostras=200, seed=RANDOM_SEED, output_path=csv_a)
    df_b = gerar_dataset_historico(n_amostras=200, seed=RANDOM_SEED, output_path=csv_b)
    assert auditar_dataset(df_a, csv_a)["sha256"] == auditar_dataset(df_b, csv_b)["sha256"]

    stream = gerar_stream_producao()
    var_a = CicloRetreinoHumano.gerar_exemplos_sinteticos_do_novo_erro(stream[3], estado_confirmado=1, n_variacoes=5, seed=RANDOM_SEED)
    var_b = CicloRetreinoHumano.gerar_exemplos_sinteticos_do_novo_erro(stream[3], estado_confirmado=1, n_variacoes=5, seed=RANDOM_SEED)
    assert var_a == var_b


def test_preprocessador_codigos_ineditos(ambiente_treino) -> None:
    """Prova que `OneHotEncoder(handle_unknown='ignore')` aceita códigos inéditos (512, 777) sem falhar."""
    prep = criar_preprocessador(scale_numeric=True)
    prep.fit(ambiente_treino["X_train"])
    amostra_inedita = ambiente_treino["X_test"].iloc[:2].copy()
    amostra_inedita["codigo_log"] = ["512", "777"]
    transformada = prep.transform(amostra_inedita)
    assert transformada.shape[0] == 2


def test_avaliacao_limiar_cv_e_xai_fiel_ao_modelo(ambiente_treino) -> None:
    """Verifica que o limiar 0.30 sobe o Recall face a 0.50 e que o XAI gera `+pp no risco` reais."""
    rf = ambiente_treino["treino_info"]["models"]["Random Forest"]
    res_limiar = avaliar_com_limiar_cv(rf, ambiente_treino["X_test"], ambiente_treino["y_test"], limiar=0.30)
    assert res_limiar["limiar_aplicado"] == 0.30
    assert res_limiar["recall"] >= ambiente_treino["test_res"]["Random Forest"]["recall"]
    assert 0.0 <= res_limiar["brier_score"] <= 1.0

    stream = gerar_stream_producao()
    razoes = explicar_evento_local(stream[1], ambiente_treino["xai_info"], model=rf)
    assert any("pp no risco" in r for r in razoes)
