"""Demonstração interativa ponta-a-ponta (do 0) do sistema LogSentinel IA.

Modos de utilização:
    python demo.py              # Demo interativa passo a passo (para apresentar ao vivo)
    python demo.py --auto       # Executa todas as fases automaticamente sem pausas
    python demo.py --do-zero    # Re-executa o treino completo (src.main) e depois a demo
    python demo.py --reset      # Repõe apenas a Base de Conhecimento e filas ao Estado 0
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from config.settings import (
    AUDIT_LOG_PATH,
    BEST_MODEL_PATH,
    DATASET_PATH,
    HUMAN_RESOLVED_PATH,
    KNOWLEDGE_BASE_PATH,
    METRICS_DIR,
    RANDOM_SEED,
    UNKNOWN_LOGS_PATH,
    ZONA_INCERTEZA_MIN,
    ZONA_INCERTEZA_MAX,
)
from src.human_retraining import CicloRetreinoHumano
from src.knowledge_base import KnowledgeBase
from src.main import executar_pipeline_completo
from src.monitor_engine import LogMonitorAI

SUMMARY_PATH: Path = METRICS_DIR / "experiment_summary.json"


def _pausa(auto: bool, mensagem: str = "Prima ENTER para avançar para a próxima fase...") -> None:
    if not auto:
        input(f"\n[DEMO] {mensagem}")


def _imprimir_titulo(fase: str, descricao: str) -> None:
    barra = "=" * 78
    print(f"\n{barra}")
    print(f" {fase} — {descricao}")
    print(barra)


def repor_estado_inicial() -> KnowledgeBase:
    """Repõe a Base de Conhecimento e limpa filas temporárias para iniciar a demo do 0."""
    # O QUE FAZ: Apaga erros aprendidos antes (ex.: 707) deixando apenas os 3 códigos base (204, 307, 409)
    # PORQUÊ: Garante que a demonstração em aula começa sempre de forma limpa e previsível no Estado 0
    kb = KnowledgeBase(KNOWLEDGE_BASE_PATH)
    kb.reset_inicial()

    for caminho in (UNKNOWN_LOGS_PATH, AUDIT_LOG_PATH):
        caminho.parent.mkdir(parents=True, exist_ok=True)
        caminho.write_text("", encoding="utf-8")

    if HUMAN_RESOLVED_PATH.exists():
        HUMAN_RESOLVED_PATH.unlink()

    return kb


def _carregar_ou_treinar_artefactos(do_zero: bool) -> tuple[Any, dict[str, Any]]:
    """Garante modelo base treinado, metadados XAI e limiar ótimo CV disponíveis."""
    # PORQUÊ: Em demo normal reutilizamos o modelo já validado (instantâneo); com --do-zero re-treinamos tudo de raiz
    if do_zero or not BEST_MODEL_PATH.exists() or not SUMMARY_PATH.exists() or not DATASET_PATH.exists():
        print("\n[FASE 0] A executar pipeline completa de raiz (dados, 5-Fold CV, teste N=300)...")
        executar_pipeline_completo()

    modelo = joblib.load(BEST_MODEL_PATH)
    summary = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
    return modelo, summary


def _obter_codigo_demo(auto: bool, codigo_cli: str, kb: KnowledgeBase) -> str:
    """Seleciona um código inédito válido para demonstrar o escalamento humano."""
    codigo_sugerido = codigo_cli.strip() or "707"
    codigos_existentes = {"100", "999"} | set(kb.listar_codigos())

    if auto:
        if codigo_sugerido in codigos_existentes:
            return "707"
        return codigo_sugerido

    while True:
        entrada = input(
            f"\n[DEMO] Introduza um código de erro inédito para testar (ex.: 707, 808) "
            f"[ENTER = {codigo_sugerido}]: "
        ).strip()
        escolhido = entrada or codigo_sugerido
        if not escolhido.isalnum():
            print("  ! Use apenas dígitos ou letras simples (ex.: 707).")
            continue
        if escolhido in codigos_existentes:
            print(f"  ! O código '{escolhido}' já existe na Base de Conhecimento {sorted(codigos_existentes)}. Escolha um código novo.")
            continue
        return escolhido


def _obter_metricas_demo(auto: bool) -> dict[str, Any]:
    """Permite usar métricas padrão de falha ou introduzir métricas novas ao vivo."""
    padrao = {
        "servidor_id": "srv-files-03",
        "utilizador_final": "joao.silva@empresa.pt",
        "hora_atualizacao": 2,
        "dia_semana": 4,
        "utilizacao_ram": 89.5,
        "carga_cpu": 82.0,
        "freq_warnings_logs": 15,
    }
    if auto:
        return padrao

    resp = input(
        "\n[DEMO] Usar telemetria padrão de incidente (RAM 89.5%, CPU 82%, 15 warnings, 02h)? "
        "[ENTER = sim / 'n' = personalizar]: "
    ).strip().lower()
    if resp not in ("n", "nao", "não"):
        return padrao

    def _ler_num(label: str, default: float, minimo: float, maximo: float, is_int: bool = False) -> float | int:
        while True:
            bruto = input(f"  {label} [ENTER = {default}]: ").strip().replace(",", ".")
            if not bruto:
                return int(default) if is_int else float(default)
            try:
                val = int(bruto) if is_int else float(bruto)
                if minimo <= val <= maximo:
                    return val
                print(f"  ! Valor fora dos limites físicos ({minimo} a {maximo}).")
            except ValueError:
                print("  ! Introduza um número válido.")

    servidor = input(f"  ID do servidor [ENTER = {padrao['servidor_id']}]: ").strip() or padrao["servidor_id"]
    utilizador = input(f"  Email do utilizador [ENTER = {padrao['utilizador_final']}]: ").strip() or padrao["utilizador_final"]
    return {
        "servidor_id": servidor,
        "utilizador_final": utilizador,
        "utilizacao_ram": _ler_num("Utilização de RAM (%)", padrao["utilizacao_ram"], 0.0, 100.0),
        "carga_cpu": _ler_num("Carga de CPU (%)", padrao["carga_cpu"], 0.0, 100.0),
        "freq_warnings_logs": _ler_num("Warnings nos últimos 15 min", padrao["freq_warnings_logs"], 0, 200, is_int=True),
        "hora_atualizacao": _ler_num("Hora (0-23)", padrao["hora_atualizacao"], 0, 23, is_int=True),
        "dia_semana": _ler_num("Dia da semana (0=Seg .. 6=Dom)", padrao["dia_semana"], 0, 6, is_int=True),
    }


def _construir_resolucao_humana(auto: bool, codigo: str) -> dict[str, dict[str, Any]]:
    """Obtém a análise da equipa humana para o código inédito (default em --auto ou escrita ao vivo)."""
    titulo_padrao = f"Falha Crítica de Montagem NFS / Partilha Corporativa (Código {codigo})"
    severidade_padrao = "CRÍTICA"
    causa_padrao = "Perda temporária de montagem de rede corporativa sob pico de RAM e avisos."
    passos_padrao = [
        "1. Guardar ficheiros locais pendentes no Ambiente de Trabalho.",
        "2. Executar 'Reconectar Unidades de Rede' na ferramenta corporativa.",
        "3. Aguardar 30 segundos e validar o acesso às pastas partilhadas.",
    ]

    if not auto:
        print(f"\n[EQUIPA HUMANA] Análise manual do incidente inédito (Código {codigo}):")
        print("  (A IA não conhece este erro — como engenheiro humano, defina a causa e a solução)")

        titulo_custom = input(f"  Título do erro [ENTER = {titulo_padrao}]: ").strip()
        if titulo_custom:
            titulo_padrao = titulo_custom

        while True:
            causa_custom = input("  Causa raiz encontrada por si (ou 'padrao' p/ exemplo): ").strip()
            if causa_custom.lower() in ("padrao", "padrão"):
                break
            if causa_custom:
                causa_padrao = causa_custom
                break
            print("  ! Escreva a causa raiz que identificou (ou escreva 'padrao').")

        sev_custom = input(f"  Severidade (BAIXA / MEDIA / ALTA / CRITICA) [ENTER = {severidade_padrao}]: ").strip().upper()
        if sev_custom:
            severidade_padrao = sev_custom

        print("  Passos de solução para enviar ao utilizador final:")
        passo_1 = input("    Passo 1 [ENTER = usar 3 passos de exemplo]: ").strip()
        if passo_1:
            passos_custom = [passo_1 if passo_1.startswith("1.") else f"1. {passo_1}"]
            for num in (2, 3):
                p_extra = input(f"    Passo {num} (opcional, ENTER para terminar): ").strip()
                if not p_extra:
                    break
                passos_custom.append(p_extra if p_extra.startswith(f"{num}.") else f"{num}. {p_extra}")
            passos_padrao = passos_custom

    return {
        codigo: {
            "estado_confirmado": 1,
            "titulo": titulo_padrao,
            "severidade": severidade_padrao,
            "causa_raiz": causa_padrao,
            "mensagem_utilizador_final": (
                f"Detetámos uma falha conhecida aprendida pela engenharia (Código {codigo}). "
                "Siga os passos abaixo:"
            ),
            "passos_solucao": passos_padrao,
        }
    }


def executar_demo(auto: bool = False, do_zero: bool = False, codigo_cli: str = "707") -> None:
    """Executa a demonstração completa em 5 fases a partir do Estado 0."""
    _imprimir_titulo("FASE 0", "Preparação do Estado Inicial (Base Limpa)")
    modelo, summary = _carregar_ou_treinar_artefactos(do_zero=do_zero)
    kb = repor_estado_inicial()

    limiar_cv = float(summary["otimizacao_limiar_cv"]["melhor_limiar_f2"])
    xai_info = summary["xai"]
    best_rf_params = summary["melhores_hiperparametros"]["Random Forest"]

    # O QUE FAZ: Instancia o agente com o modelo treinado + Base de Conhecimento + limiar 0.30 (F2)
    # PORQUÊ: Usar limiar 0.30 (em vez de 0.50) apanha mais falhas críticas (Recall 80% vs 75%)
    monitor = LogMonitorAI(
        model=modelo,
        knowledge_base=kb,
        xai_info=xai_info,
        limiar_decisao=limiar_cv,
        zona_incerteza=(ZONA_INCERTEZA_MIN, ZONA_INCERTEZA_MAX),
        unknown_logs_path=UNKNOWN_LOGS_PATH,
        audit_log_path=AUDIT_LOG_PATH,
    )

    print(f"Modelo carregado       : Random Forest regularizada ({BEST_MODEL_PATH.name})")
    print(f"Limiar operacional CV  : {limiar_cv:.2f} (otimizado para Recall/F2 em 5-Fold CV)")
    print(f"Códigos iniciais na KB : {kb.listar_codigos()}")
    print(f"Fila de desconhecidos  : {UNKNOWN_LOGS_PATH} (vazia)")

    # ------------------------------------------------------------------ FASE 1
    _pausa(auto)
    _imprimir_titulo("FASE 1", "Evento de Rotina (Código 100 — Operação Normal)")
    ev_normal = {
        "evento_id": "DEMO-001",
        "servidor_id": "srv-app-01",
        "utilizador_final": "ana.ferreira@empresa.pt",
        "hora_atualizacao": 11,
        "dia_semana": 2,
        "utilizacao_ram": 38.0,
        "carga_cpu": 32.0,
        "freq_warnings_logs": 1,
        "codigo_log": "100",
    }
    res_1 = monitor.processar_evento(ev_normal)
    print(f"Ação               : {res_1['acao']} | Probabilidade falha: {res_1['prob_falha']:.4f}")
    print(f"Notificação user   : {res_1['notificacao_utilizador_final']}")

    # ------------------------------------------------------------------ FASE 2
    _pausa(auto)
    _imprimir_titulo("FASE 2", "Erro Conhecido na Base de Conhecimento (Código 204)")
    ev_conhecido = {
        "evento_id": "DEMO-002",
        "servidor_id": "srv-db-02",
        "utilizador_final": "bruno.costa@empresa.pt",
        "hora_atualizacao": 2,
        "dia_semana": 4,
        "utilizacao_ram": 92.0,
        "carga_cpu": 81.0,
        "freq_warnings_logs": 14,
        "codigo_log": "204",
    }
    res_2 = monitor.processar_evento(ev_conhecido)
    print(f"Ação               : {res_2['acao']} | Probabilidade falha: {res_2['prob_falha']:.4f}")
    print("\n--- Mensagem Enviada Automaticamente ao Utilizador Final ---")
    print(res_2["notificacao_utilizador_final"])

    # ------------------------------------------------------------------ FASE 3
    _pausa(auto)
    codigo_novo = _obter_codigo_demo(auto=auto, codigo_cli=codigo_cli, kb=kb)
    metricas_novo = _obter_metricas_demo(auto=auto)
    _imprimir_titulo("FASE 3", f"Erro Inédito em Produção (Código {codigo_novo} — Nunca Visto!)")
    ev_novo = {
        "evento_id": "DEMO-003",
        **metricas_novo,
        "codigo_log": codigo_novo,
    }
    res_3 = monitor.processar_evento(ev_novo)
    print(f"Ação               : {res_3['acao']} | Probabilidade falha: {res_3['prob_falha']:.4f}")
    print(f"\nMensagem ao utilizador final:\n  {res_3['notificacao_utilizador_final']}")
    print(f"\nAlerta enviado à equipa humana:\n  {res_3['notificacao_equipa_humana']}")
    print(f"\nGuardado em fila   : {UNKNOWN_LOGS_PATH}")

    # ------------------------------------------------------------------ FASE 4
    _pausa(auto)
    _imprimir_titulo("FASE 4", f"Análise Humana + Retreino HITL + Quality Gate (Código {codigo_novo})")
    # O QUE FAZ: Lê o log inédito guardado na fila, aplica validação anti-poisoning, retreina e verifica Quality Gate
    # PORQUÊ: Fecha o ciclo Human-in-the-Loop (HITL) — só promove o novo modelo se não degradar Recall/F1
    ciclo = CicloRetreinoHumano(
        knowledge_base=kb,
        unknown_logs_path=UNKNOWN_LOGS_PATH,
        human_resolved_path=HUMAN_RESOLVED_PATH,
    )
    pendentes = ciclo.ler_fila_pendentes()
    print(f"Logs pendentes lidos da fila : {len(pendentes)} (evento {pendentes[0]['evento_id']}, código '{pendentes[0]['codigo_log']}')")

    resolucoes = _construir_resolucao_humana(auto=auto, codigo=codigo_novo)
    df_historico = pd.read_csv(DATASET_PATH)

    rt = ciclo.executar_ciclo_retreino(
        df_historico=df_historico,
        resolucoes_humanas=resolucoes,
        best_rf_params=best_rf_params,
        seed=RANDOM_SEED,
    )
    # Atualiza o modelo ativo em memória sem precisar de reiniciar o monitor do servidor
    monitor.atualizar_modelo(rt["modelo_retreinado"])

    print(f"\nQuality Gate aprovado : {rt['aprovado_quality_gate']}")
    print(f"Códigos aprendidos    : {rt['codigos_aprendidos']}")
    print(f"Registos incorporados : +{rt['n_registos_adicionados_treino']}")
    print(f"Recall 5-Fold CV      : {rt['recall_cv_antes']:.4f} -> {rt['recall_cv_depois']:.4f}")
    print(f"Cobertura novo código : {rt['cobertura_novos_antes']:.0%} -> {rt['cobertura_novos_depois']:.0%}")
    print(f"KB atualizada         : {kb.listar_codigos()}")
    sol_aprendida = kb.obter_solucao(codigo_novo)
    if sol_aprendida:
        print(f"Causa raiz gravada    : {sol_aprendida['causa_raiz']}")

    # ------------------------------------------------------------------ FASE 5
    _pausa(auto)
    _imprimir_titulo("FASE 5", f"Reincidência do Código {codigo_novo} Pós-Retreino (Aprendizagem Efetiva)")
    ev_reincidencia = {**ev_novo, "evento_id": "DEMO-004"}
    res_5 = monitor.processar_evento(ev_reincidencia)
    print(f"Ação               : {res_5['acao']} | Probabilidade falha: {res_5['prob_falha']:.4f}")
    if sol_aprendida:
        print(f"Causa raiz na KB   : {sol_aprendida['causa_raiz']} (Severidade: {sol_aprendida['severidade']})")
    print("\n--- Nova Mensagem Enviada Automaticamente ao Utilizador Final ---")
    print(res_5["notificacao_utilizador_final"])
    print(f"\nAuditoria SHA-256 registada em: {AUDIT_LOG_PATH}")
    print("\n[FIM DA DEMO] Para repor tudo ao Estado 0 antes da próxima execução: python demo.py --reset\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Demonstração interativa ponta-a-ponta do LogSentinel IA.")
    parser.add_argument("--auto", action="store_true", help="Executa todas as fases sem pausas interativas.")
    parser.add_argument("--do-zero", action="store_true", help="Re-executa o treino completo (src.main) antes da demo.")
    parser.add_argument("--reset", action="store_true", help="Repõe apenas a KB e filas pendentes ao Estado 0 e termina.")
    parser.add_argument("--codigo", default="707", help="Código de erro inédito a testar na Fase 3 (padrão: 707).")
    args = parser.parse_args()

    if args.reset:
        kb = repor_estado_inicial()
        print(f"[RESET] Estado 0 reposto. Códigos base na KB: {kb.listar_codigos()}")
        return

    executar_demo(auto=args.auto, do_zero=args.do_zero, codigo_cli=args.codigo)


if __name__ == "__main__":
    main()
