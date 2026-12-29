"""Demonstração em fluxo contínuo (leitura sequencial de logs do 0) do LogSentinel IA.

Simula o servidor a receber logs em tempo real, linha a linha:
- Logs normais (código 100): passam discretamente para auditoria.
- Erros conhecidos (ex.: 204, 307): destaca o diagnóstico XAI e envia a solução ao utilizador.
- Erro inédito (ex.: 707 ou outro definido ao vivo): suspende a automação, alerta a
  engenharia, permite escrever a causa raiz e os passos (HITL), executa o retreino
  com Quality Gate e retoma a leitura — resolvendo a reincidência logo a seguir.

Modos de utilização:
    python demo.py              # Demo interativa em stream (para apresentar ao vivo)
    python demo.py --auto       # Corre todo o stream + HITL sem pausas interativas
    python demo.py --do-zero    # Re-treina todo o modelo (src.main) antes de iniciar o stream
    python demo.py --csv 15     # Lê os primeiros N logs reais de data/logs_servidor.csv
    python demo.py --reset      # Repõe a Base de Conhecimento e filas ao Estado 0
"""

from __future__ import annotations

import argparse
import json
import time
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
    ZONA_INCERTEZA_MAX,
    ZONA_INCERTEZA_MIN,
)
from src.human_retraining import CicloRetreinoHumano
from src.knowledge_base import KnowledgeBase
from src.main import executar_pipeline_completo
from src.monitor_engine import LogMonitorAI

SUMMARY_PATH: Path = METRICS_DIR / "experiment_summary.json"


def _pausa(auto: bool, mensagem: str = "Prima ENTER para continuar a ler os logs...") -> None:
    if not auto:
        input(f"\n[DEMO] {mensagem}")


def _imprimir_titulo(titulo: str, subtitulo: str) -> None:
    barra = "=" * 78
    print(f"\n{barra}")
    print(f" {titulo} — {subtitulo}")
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
    """Seleciona um código inédito válido para simular no fluxo de logs."""
    codigo_sugerido = codigo_cli.strip() or "707"
    codigos_existentes = {"100", "999"} | set(kb.listar_codigos())

    if auto:
        return "707" if codigo_sugerido in codigos_existentes else codigo_sugerido

    while True:
        entrada = input(
            f"\n[CONFIG] Código de erro inédito a injetar no stream (ex.: 707, 808) "
            f"[ENTER = {codigo_sugerido}]: "
        ).strip()
        escolhido = entrada or codigo_sugerido
        if not escolhido.isalnum():
            print("  ! Use apenas dígitos ou letras simples (ex.: 707).")
            continue
        if escolhido in codigos_existentes:
            print(f"  ! O código '{escolhido}' já é conhecido {sorted(codigos_existentes)}. Escolha um código inédito.")
            continue
        return escolhido


def _obter_metricas_demo(auto: bool) -> dict[str, Any]:
    """Permite usar métricas padrão para o erro inédito ou escrever telemetria nova ao vivo."""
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
        "[CONFIG] Usar telemetria padrão no erro inédito (RAM 89.5%, CPU 82%, 15 warnings, 02h)? "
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
        print(f"\n[EQUIPA HUMANA] A IA parou por desconhecer o Código {codigo}. Defina a análise técnica:")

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


def _construir_stream_demo(codigo_novo: str, metricas_novo: dict[str, Any]) -> list[dict[str, Any]]:
    """Cria uma sequência contínua realista de 10 logs (normais, conhecidos, inédito e reincidência)."""
    ev_inedito_1 = {
        "evento_id": "LIVE-006",
        "timestamp": "09:14:22",
        **metricas_novo,
        "codigo_log": codigo_novo,
        "mensagem_log": f"CRITICAL [srv-mon] Anomalia não catalogada detetada (Código {codigo_novo}).",
    }
    ev_inedito_2 = {
        "evento_id": "LIVE-009",
        "timestamp": "09:19:45",
        **metricas_novo,
        "codigo_log": codigo_novo,
        "mensagem_log": f"CRITICAL [srv-mon] Novo evento recorrente detetado (Código {codigo_novo}).",
    }
    return [
        {
            "evento_id": "LIVE-001", "timestamp": "09:01:05", "servidor_id": "srv-app-01",
            "utilizador_final": "ana.ferreira@empresa.pt", "hora_atualizacao": 9, "dia_semana": 2,
            "utilizacao_ram": 36.2, "carga_cpu": 28.4, "freq_warnings_logs": 1, "codigo_log": "100",
            "mensagem_log": "INFO Verificação periódica concluída.",
        },
        {
            "evento_id": "LIVE-002", "timestamp": "09:03:40", "servidor_id": "srv-auth-02",
            "utilizador_final": "tiago.silva@empresa.pt", "hora_atualizacao": 9, "dia_semana": 2,
            "utilizacao_ram": 44.8, "carga_cpu": 39.1, "freq_warnings_logs": 2, "codigo_log": "100",
            "mensagem_log": "INFO Autenticação LDAP operacional.",
        },
        {
            "evento_id": "LIVE-003", "timestamp": "09:06:12", "servidor_id": "srv-db-02",
            "utilizador_final": "bruno.costa@empresa.pt", "hora_atualizacao": 2, "dia_semana": 4,
            "utilizacao_ram": 92.0, "carga_cpu": 81.0, "freq_warnings_logs": 14, "codigo_log": "204",
            "mensagem_log": "ERROR [patch-agent] Memory Leak crítico acima de 90%.",
        },
        {
            "evento_id": "LIVE-004", "timestamp": "09:08:50", "servidor_id": "srv-api-01",
            "utilizador_final": "ines.martins@empresa.pt", "hora_atualizacao": 10, "dia_semana": 2,
            "utilizacao_ram": 41.5, "carga_cpu": 33.0, "freq_warnings_logs": 1, "codigo_log": "100",
            "mensagem_log": "INFO Healthcheck API 200 OK.",
        },
        {
            "evento_id": "LIVE-005", "timestamp": "09:11:18", "servidor_id": "srv-web-01",
            "utilizador_final": "ana.ferreira@empresa.pt", "hora_atualizacao": 10, "dia_semana": 2,
            "utilizacao_ram": 49.0, "carga_cpu": 37.5, "freq_warnings_logs": 2, "codigo_log": "100",
            "mensagem_log": "INFO Cache de sessão atualizada.",
        },
        ev_inedito_1,
        {
            "evento_id": "LIVE-007", "timestamp": "09:16:02", "servidor_id": "srv-app-01",
            "utilizador_final": "diogo.ferreira@empresa.pt", "hora_atualizacao": 11, "dia_semana": 2,
            "utilizacao_ram": 39.0, "carga_cpu": 30.2, "freq_warnings_logs": 1, "codigo_log": "100",
            "mensagem_log": "INFO Telemetria normal.",
        },
        {
            "evento_id": "LIVE-008", "timestamp": "09:17:30", "servidor_id": "srv-net-01",
            "utilizador_final": "carla.mendes@empresa.pt", "hora_atualizacao": 14, "dia_semana": 3,
            "utilizacao_ram": 76.2, "carga_cpu": 82.0, "freq_warnings_logs": 13, "codigo_log": "307",
            "mensagem_log": "ERROR [net-gateway] Timeout ao pool SQL (30000ms).",
        },
        ev_inedito_2,
        {
            "evento_id": "LIVE-010", "timestamp": "09:22:10", "servidor_id": "srv-web-02",
            "utilizador_final": "tiago.silva@empresa.pt", "hora_atualizacao": 11, "dia_semana": 2,
            "utilizacao_ram": 35.4, "carga_cpu": 27.1, "freq_warnings_logs": 0, "codigo_log": "100",
            "mensagem_log": "INFO Verificação concluída sem alertas.",
        },
    ]


def _executar_retreino_hitl(
    monitor: LogMonitorAI,
    kb: KnowledgeBase,
    best_rf_params: dict[str, Any],
    codigo_novo: str,
    auto: bool,
) -> dict[str, Any]:
    """Lê a fila pendente, recolhe a análise humana e promove modelo se passar no Quality Gate."""
    ciclo = CicloRetreinoHumano(
        knowledge_base=kb,
        unknown_logs_path=UNKNOWN_LOGS_PATH,
        human_resolved_path=HUMAN_RESOLVED_PATH,
    )
    pendentes = ciclo.ler_fila_pendentes()
    print(f"\n  [HITL] Fila pendente ({UNKNOWN_LOGS_PATH.name}): {len(pendentes)} registo(s)")

    resolucoes = _construir_resolucao_humana(auto=auto, codigo=codigo_novo)
    df_historico = pd.read_csv(DATASET_PATH)

    rt = ciclo.executar_ciclo_retreino(
        df_historico=df_historico,
        resolucoes_humanas=resolucoes,
        best_rf_params=best_rf_params,
        seed=RANDOM_SEED,
    )
    monitor.atualizar_modelo(rt["modelo_retreinado"])
    sol_gravada = kb.obter_solucao(codigo_novo)

    print(f"\n  [RETREINO HITL CONCLUÍDO]")
    print(f"  Quality Gate aprovado : {rt['aprovado_quality_gate']}")
    print(f"  Códigos aprendidos    : {rt['codigos_aprendidos']} (+{rt['n_registos_adicionados_treino']} registos)")
    print(f"  Recall 5-Fold CV      : {rt['recall_cv_antes']:.4f} -> {rt['recall_cv_depois']:.4f}")
    print(f"  Cobertura novo código : {rt['cobertura_novos_antes']:.0%} -> {rt['cobertura_novos_depois']:.0%}")
    if sol_gravada:
        print(f"  Causa raiz gravada    : {sol_gravada['causa_raiz']}")
    print(f"  KB atualizada         : {kb.listar_codigos()}")
    return rt


def executar_stream_csv(limite: int, do_zero: bool = False) -> None:
    """Lê os primeiros N registos reais de data/logs_servidor.csv e mostra a decisão de cada um."""
    _imprimir_titulo("MODO LEITURA CSV", f"Análise sequencial dos primeiros {limite} logs de {DATASET_PATH.name}")
    modelo, summary = _carregar_ou_treinar_artefactos(do_zero=do_zero)
    kb = repor_estado_inicial()
    limiar_cv = float(summary["otimizacao_limiar_cv"]["melhor_limiar_f2"])

    monitor = LogMonitorAI(
        model=modelo,
        knowledge_base=kb,
        xai_info=summary["xai"],
        limiar_decisao=limiar_cv,
        zona_incerteza=(ZONA_INCERTEZA_MIN, ZONA_INCERTEZA_MAX),
        unknown_logs_path=UNKNOWN_LOGS_PATH,
        audit_log_path=AUDIT_LOG_PATH,
    )

    df = pd.read_csv(DATASET_PATH, dtype={"codigo_log": str}).head(limite)
    contagem = {"NORMAL": 0, "CONHECIDO": 0, "ESCALADO": 0}
    for idx, row in df.iterrows():
        ev = row.to_dict()
        res = monitor.processar_evento(ev)
        cab = (
            f"[{idx + 1:02d}/{len(df):02d}] {ev['evento_id']} | {ev['servidor_id']} | "
            f"Cod={res['codigo_log']} | RAM={ev['utilizacao_ram']:.1f}% CPU={ev['carga_cpu']:.1f}% "
            f"Warn={ev['freq_warnings_logs']} | Risco={res['prob_falha']:.1%}"
        )
        if res["acao"] == "OPERACAO_NORMAL_MONITORIZADA":
            contagem["NORMAL"] += 1
            print(f"{cab} -> [NORMAL]")
        elif res["acao"] == "SOLUCAO_ENVIADA_UTILIZADOR_FINAL":
            contagem["CONHECIDO"] += 1
            print(f"{cab} -> [ERRO CONHECIDO -> SOLUÇÃO ENVIADA]")
            print(f"    Diagnóstico: {res['titulo_erro']}")
        else:
            contagem["ESCALADO"] += 1
            print(f"{cab} -> [DESCONHECIDO/INCERTO -> ESCALADO À ENGENHARIA]")

    print(
        f"\n[RESUMO CSV] Lidos={len(df)} | Normais={contagem['NORMAL']} | "
        f"Conhecidos resolvidos={contagem['CONHECIDO']} | Escalados={contagem['ESCALADO']}"
    )


def executar_demo(auto: bool = False, do_zero: bool = False, codigo_cli: str = "707") -> None:
    """Executa a demonstração em stream contínuo de logs com paragem automática nos erros."""
    _imprimir_titulo("ESTADO 0", "Preparação do Monitor Contínuo LogSentinel IA")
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

    print(f"Modelo ativo          : Random Forest regularizada ({BEST_MODEL_PATH.name})")
    print(f"Limiar operacional CV : {limiar_cv:.2f} (otimizado para Recall/F2 em 5-Fold CV)")
    print(f"Códigos na KB inicial : {kb.listar_codigos()}")
    print(f"Fila de desconhecidos : {UNKNOWN_LOGS_PATH.name} (vazia)")

    codigo_novo = _obter_codigo_demo(auto=auto, codigo_cli=codigo_cli, kb=kb)
    metricas_novo = _obter_metricas_demo(auto=auto)
    stream = _construir_stream_demo(codigo_novo=codigo_novo, metricas_novo=metricas_novo)

    _pausa(auto, "Prima ENTER para iniciar a leitura contínua dos logs do servidor...")
    _imprimir_titulo("MONITORIZAÇÃO EM TEMPO REAL", f"A analisar fluxo contínuo de {len(stream)} logs")

    stats = {"normais": 0, "conhecidos": 0, "aprendidos": 0, "reincidencias": 0}
    aprendido_nesta_sessao = False
    atraso_linha = 0.0 if auto else 0.45

    for idx, ev in enumerate(stream, start=1):
        if atraso_linha > 0:
            time.sleep(atraso_linha)

        res = monitor.processar_evento(ev)
        prefixo = (
            f"[{idx:02d}/{len(stream):02d}] {ev['timestamp']} | {ev['servidor_id']} | "
            f"Cod={res['codigo_log']} | RAM={ev['utilizacao_ram']:.1f}% CPU={ev['carga_cpu']:.1f}% "
            f"Warn={ev['freq_warnings_logs']} | Risco={res['prob_falha']:.1%}"
        )

        if res["acao"] == "OPERACAO_NORMAL_MONITORIZADA":
            stats["normais"] += 1
            print(f"{prefixo} -> [NORMAL] Auditoria registada")
            continue

        if res["acao"] == "SOLUCAO_ENVIADA_UTILIZADOR_FINAL":
            if aprendido_nesta_sessao and res["codigo_log"] == codigo_novo:
                stats["reincidencias"] += 1
                etiqueta = "REINCIDÊNCIA APRENDIDA -> AUTO-RESOLVIDO!"
                stats["conhecidos"] += 1
            else:
                stats["conhecidos"] += 1
                etiqueta = "ERRO CONHECIDO -> SOLUÇÃO ENVIADA"

            print(f"\n>>> {prefixo} -> [{etiqueta}]")
            sol = kb.obter_solucao(res["codigo_log"])
            if sol:
                print(f"    Causa raiz (KB) : {sol['causa_raiz']} (Severidade: {sol['severidade']})")
            print("    --- Mensagem enviada ao utilizador final ---")
            for linha in res["notificacao_utilizador_final"].splitlines():
                print(f"    {linha}")
            print("-" * 78)
            # Pausa no primeiro erro conhecido (204) e na reincidência pós-HITL para explicação ao professor
            if res["codigo_log"] == "204" or (aprendido_nesta_sessao and res["codigo_log"] == codigo_novo):
                _pausa(auto)
            continue

        # Ramo de erro desconhecido / inédito -> PARA o stream, alerta humanos e aprende via HITL!
        print(f"\n>>> {prefixo} -> [ERRO DESCONHECIDO! AUTOMAÇÃO SUSPENSA]")
        print(f"    Utilizador final : {res['notificacao_utilizador_final']}")
        print(f"    Alerta engenharia: {res['notificacao_equipa_humana']}")
        print(f"    Guardado em fila : {UNKNOWN_LOGS_PATH}")

        _pausa(auto, f"Prima ENTER para simular a análise humana (HITL) ao Código {codigo_novo}...")
        _executar_retreino_hitl(
            monitor=monitor,
            kb=kb,
            best_rf_params=best_rf_params,
            codigo_novo=codigo_novo,
            auto=auto,
        )
        aprendido_nesta_sessao = True
        stats["aprendidos"] += 1
        _pausa(auto, "Modelo atualizado! Prima ENTER para retomar a leitura dos próximos logs...")

    _imprimir_titulo("RESUMO DO FLUXO CONTÍNUO", "Monitorização concluída com sucesso")
    print(f"Logs analisados no stream        : {len(stream)}")
    print(f"Operação normal (sem incómodo)   : {stats['normais']}")
    print(f"Erros resolvidos automaticamente : {stats['conhecidos']} (inclui {stats['reincidencias']} reincidência do cód. {codigo_novo})")
    print(f"Erros inéditos aprendidos (HITL) : {stats['aprendidos']}")
    print(f"Códigos na KB final              : {kb.listar_codigos()}")
    print(f"Auditoria SHA-256 gravada em     : {AUDIT_LOG_PATH}")
    print("\n[FIM DA DEMO] Para repor tudo ao Estado 0 antes da próxima execução: python demo.py --reset\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Demonstração em fluxo contínuo de logs do LogSentinel IA.")
    parser.add_argument("--auto", action="store_true", help="Corre o stream e o HITL automaticamente sem pausas.")
    parser.add_argument("--do-zero", action="store_true", help="Re-executa o treino completo (src.main) antes do stream.")
    parser.add_argument("--reset", action="store_true", help="Repõe apenas a KB e filas pendentes ao Estado 0 e termina.")
    parser.add_argument("--codigo", default="707", help="Código de erro inédito a injetar no stream (padrão: 707).")
    parser.add_argument("--csv", type=int, default=0, metavar="N", help="Lê e classifica os primeiros N logs reais de logs_servidor.csv.")
    args = parser.parse_args()

    if args.reset:
        kb = repor_estado_inicial()
        print(f"[RESET] Estado 0 reposto. Códigos base na KB: {kb.listar_codigos()}")
        return

    if args.csv > 0:
        executar_stream_csv(limite=args.csv, do_zero=args.do_zero)
        return

    executar_demo(auto=args.auto, do_zero=args.do_zero, codigo_cli=args.codigo)


if __name__ == "__main__":
    main()
