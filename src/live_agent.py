"""Agente operacional contínuo (CLI/interativo) do sistema LogSentinel IA.

Demonstra e executa o ciclo automático completo em produção:
1. Carrega o modelo treinado (`outputs/models/best_model.joblib`) e a Base de
   Conhecimento persistente (`data/knowledge_base.json`).
2. Classifica eventos em tempo real:
   - Operação normal -> registo silencioso em auditoria.
   - Erro conhecido  -> notifica imediatamente o utilizador final com XAI e passos.
   - Erro inédito    -> guarda na fila de desconhecidos, alerta a equipa de
     engenharia e, assim que a engenharia fornece a solução, atualiza a Base de
     Conhecimento, retreina de forma cumulativa, valida no Quality Gate e grava
     o novo modelo em disco para reconhecer automaticamente ocorrências futuras.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from config.settings import (
    BEST_MODEL_PATH,
    DATASET_PATH,
    KNOWLEDGE_BASE_PATH,
    METRICS_DIR,
    RANDOM_SEED,
)
from src.human_retraining import CicloRetreinoHumano
from src.knowledge_base import KnowledgeBase
from src.main import executar_pipeline_completo
from src.monitor_engine import LogMonitorAI


DEFAULT_RF_PARAMS: dict[str, Any] = {
    "clf__n_estimators": 120,
    "clf__max_depth": 8,
    "clf__min_samples_split": 4,
    "clf__min_samples_leaf": 3,
    "clf__class_weight": None,
}


def carregar_contexto_producao() -> dict[str, Any]:
    """Carrega artefactos persistidos de produção (ou inicializa o treino base se faltarem)."""
    summary_path = METRICS_DIR / "experiment_summary.json"
    if not BEST_MODEL_PATH.exists() or not DATASET_PATH.exists() or not summary_path.exists():
        print("[LogSentinel IA] Artefactos base em falta — a executar treino inicial...")
        executar_pipeline_completo()

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    modelo = joblib.load(BEST_MODEL_PATH)
    kb = KnowledgeBase(KNOWLEDGE_BASE_PATH)
    df_historico = pd.read_csv(DATASET_PATH, dtype={"codigo_log": str})
    limiar = float(summary.get("otimizacao_limiar_cv", {}).get("melhor_limiar_f2", 0.30))
    rf_params = summary.get("melhores_hiperparametros", {}).get("Random Forest", DEFAULT_RF_PARAMS)
    xai_info = summary.get("xai", {"permutation_importance": [{"atributo": "utilizacao_ram"}]})

    monitor = LogMonitorAI(
        model=modelo,
        knowledge_base=kb,
        xai_info=xai_info,
        limiar_decisao=limiar,
    )
    return {
        "monitor": monitor,
        "kb": kb,
        "df_historico": df_historico,
        "rf_params": rf_params,
        "limiar": limiar,
    }


def construir_resolucao_padrao(codigo: str, estado_confirmado: int = 1) -> dict[str, Any]:
    """Gera uma resolução técnica estruturada de reserva quando usada em modo automático."""
    if estado_confirmado == 0:
        return {
            "estado_confirmado": 0,
            "titulo": f"Flutuação Transitória Catalogada (Código {codigo})",
            "severidade": "BAIXA",
            "causa_raiz": "Pico transitório sem impacto funcional validado pela equipa de engenharia.",
            "mensagem_utilizador_final": (
                f"O evento registado (Código {codigo}) foi validado como flutuação transitória sem risco."
            ),
            "passos_solucao": [],
        }
    return {
        "estado_confirmado": 1,
        "titulo": f"Anomalia Crítica Catalogada (Código {codigo})",
        "severidade": "ALTA",
        "causa_raiz": f"Incidente operacional associado ao código {codigo} analisado e validado pela engenharia.",
        "mensagem_utilizador_final": (
            f"Identificámos uma falha conhecida (Código {codigo}) validada pela equipa técnica. "
            "Siga os passos abaixo:"
        ),
        "passos_solucao": [
            "1. Guardar os ficheiros ou sessões de trabalho abertas.",
            f"2. Reiniciar o serviço cliente associado ao evento {codigo} e limpar cache temporária.",
            "3. Caso o sintoma persista após 60 segundos, validar a ligação VPN/rede corporativa.",
        ],
    }


def solicitar_resolucao_engenharia_terminal(codigo: str) -> dict[str, Any]:
    """Recolhe via terminal a validação e solução da equipa de engenharia para um código inédito."""
    print(f"\n[EQUIPA DE ENGENHARIA] Novo incidente desconhecido (Código '{codigo}') aguarda diagnóstico.")
    estado_raw = input("Confirmar rótulo real [1 = Falha/Crash (predefinido), 0 = Falso Alarme]: ").strip()
    estado = 0 if estado_raw == "0" else 1

    padrao = construir_resolucao_padrao(codigo, estado_confirmado=estado)
    if estado == 0:
        return padrao

    titulo = input(f"Título do erro [{padrao['titulo']}]: ").strip() or padrao["titulo"]
    causa = input(f"Causa raiz [{padrao['causa_raiz']}]: ").strip() or padrao["causa_raiz"]
    passos_raw = input("Passos de solução separados por '|' (Enter usa passos predefinidos): ").strip()
    if passos_raw:
        passos = [f"{idx}. {p.strip()}" for idx, p in enumerate(passos_raw.split("|"), start=1) if p.strip()]
    else:
        passos = padrao["passos_solucao"]

    return {
        "estado_confirmado": 1,
        "titulo": titulo,
        "severidade": "ALTA",
        "causa_raiz": causa,
        "mensagem_utilizador_final": (
            f"Identificámos um erro conhecido ({titulo}, Código {codigo}). Siga os passos abaixo:"
        ),
        "passos_solucao": passos,
    }


def processar_e_aprender_automaticamente(
    ctx: dict[str, Any],
    evento: dict[str, Any],
    resolucao_engenharia: dict[str, Any] | None = None,
    interactive: bool = False,
    auto_ensinar: bool = False,
    model_path: Path = BEST_MODEL_PATH,
    unknown_logs_path: Path | None = None,
    human_resolved_path: Path | None = None,
) -> dict[str, Any]:
    """Processa um evento no monitor e executa o ciclo HITL automático se o erro for desconhecido."""
    monitor: LogMonitorAI = ctx["monitor"]
    kb: KnowledgeBase = ctx["kb"]
    df_historico: pd.DataFrame = ctx["df_historico"]
    rf_params: dict[str, Any] = ctx["rf_params"]

    decisao = monitor.processar_evento(evento)
    print(f"\n[MONITOR] Evento {decisao['evento_id']} (código={decisao['codigo_log']}, p={decisao['prob_falha']:.4f}) -> {decisao['acao']}")

    if decisao["acao"] == "OPERACAO_NORMAL_MONITORIZADA":
        print("  -> Operação normal registada apenas em auditoria (sem notificar o utilizador).")
        return {"decisao": decisao, "retreino": None}

    if decisao["acao"] == "SOLUCAO_ENVIADA_UTILIZADOR_FINAL":
        print("\n" + decisao["notificacao_utilizador_final"])
        return {"decisao": decisao, "retreino": None}

    # Ramo desconhecido: já foi guardado em fila e encaminhado para a equipa de engenharia
    print("  -> Utilizador notificado da análise em curso.")
    print("  -> " + (decisao["notificacao_equipa_humana"] or ""))

    codigo = str(evento["codigo_log"])
    resolucao = resolucao_engenharia
    if resolucao is None:
        if auto_ensinar:
            resolucao = construir_resolucao_padrao(codigo, estado_confirmado=1)
        elif interactive:
            resolucao = solicitar_resolucao_engenharia_terminal(codigo)
        else:
            return {"decisao": decisao, "retreino": None}

    ciclo_kwargs: dict[str, Any] = {"knowledge_base": kb}
    if unknown_logs_path is not None:
        ciclo_kwargs["unknown_logs_path"] = unknown_logs_path
    if human_resolved_path is not None:
        ciclo_kwargs["human_resolved_path"] = human_resolved_path

    ciclo = CicloRetreinoHumano(**ciclo_kwargs)
    rt = ciclo.executar_ciclo_retreino(
        df_historico=df_historico,
        resolucoes_humanas={codigo: resolucao},
        best_rf_params=rf_params,
        seed=RANDOM_SEED,
        reset_historico_resolvidos=False,
    )

    if rt["aprovado_quality_gate"]:
        monitor.atualizar_modelo(rt["modelo_retreinado"])
        model_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(rt["modelo_retreinado"], model_path)
        print(
            f"[APRENDIZAGEM HITL] Código '{codigo}' aprendido e persistido! "
            f"Recall CV: {rt['recall_cv_antes']:.4f} -> {rt['recall_cv_depois']:.4f} | "
            f"Cobertura OOF novos códigos: {rt['cobertura_novos_depois']:.0%}"
        )
        print(f"[KNOWLEDGE BASE] Códigos atualmente conhecidos: {kb.listar_codigos()}")
    else:
        print("[APRENDIZAGEM HITL] Retreinamento retido pelo Quality Gate por regressão de métricas.")

    return {"decisao": decisao, "retreino": {k: v for k, v in rt.items() if k != "modelo_retreinado"}}


def _ler_evento_interativo() -> dict[str, Any]:
    """Lê um evento personalizado do utilizador via terminal."""
    codigo = input("Código de log (ex.: 100, 204, 707, 808): ").strip() or "707"
    ram = float(input("Utilização de RAM % [88.0]: ").strip() or "88.0")
    cpu = float(input("Carga de CPU % [80.0]: ").strip() or "80.0")
    warn = int(input("Frequência de warnings [15]: ").strip() or "15")
    hora = int(input("Hora da atualização 0-23 [2]: ").strip() or "2")
    dia = int(input("Dia da semana 0-6 [4]: ").strip() or "4")
    user = input("Email do utilizador final [alexandre@empresa.pt]: ").strip() or "alexandre@empresa.pt"
    ts = datetime.now(timezone.utc).strftime("%Y%m%d%H%M%S")
    return {
        "evento_id": f"LIVE-{codigo}-{ts}",
        "timestamp": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "servidor_id": "srv-gaia-01",
        "utilizador_final": user,
        "hora_atualizacao": hora,
        "dia_semana": dia,
        "utilizacao_ram": ram,
        "carga_cpu": cpu,
        "freq_warnings_logs": warn,
        "codigo_log": codigo,
        "mensagem_log": f"EVENT [live-agent] Ocorrência de servidor código {codigo}.",
    }


def _loop_interativo(ctx: dict[str, Any]) -> None:
    """Executa consola interativa contínua para demonstração ao vivo."""
    print("=" * 72)
    print("LOGSENTINEL IA — CONSOLA CONTÍNUA DE MONITORIZAÇÃO E APRENDIZAGEM HITL")
    print("=" * 72)
    print(f"Códigos atualmente conhecidos na KB: {ctx['kb'].listar_codigos()}")

    while True:
        print("\nOpções: [1] Enviar evento/erro personalizado | [2] Ver códigos conhecidos | [0] Sair")
        op = input("Escolha: ").strip()
        if op == "0":
            print("A terminar consola LogSentinel IA.")
            break
        if op == "2":
            print("Códigos conhecidos:", ctx["kb"].listar_codigos())
            continue
        if op == "1":
            ev = _ler_evento_interativo()
            processar_e_aprender_automaticamente(ctx, ev, interactive=True)
        else:
            print("Opção inválida.")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Agente contínuo LogSentinel IA com encaminhamento à engenharia e aprendizagem HITL automática."
    )
    parser.add_argument("--codigo", type=str, help="Código de log do evento a simular (ex.: 707).")
    parser.add_argument("--ram", type=float, default=89.5, help="Utilização de RAM em %% (predefinido: 89.5).")
    parser.add_argument("--cpu", type=float, default=82.0, help="Carga de CPU em %% (predefinido: 82.0).")
    parser.add_argument("--warnings", type=int, default=15, help="Frequência de warnings (predefinido: 15).")
    parser.add_argument("--hora", type=int, default=2, help="Hora da atualização 0-23 (predefinido: 2).")
    parser.add_argument("--dia", type=int, default=4, help="Dia da semana 0-6 (predefinido: 4).")
    parser.add_argument("--utilizador", type=str, default="joao.silva@empresa.pt", help="Email do utilizador final.")
    parser.add_argument("--titulo", type=str, help="Título da solução da engenharia (para aprendizagem automática).")
    parser.add_argument("--causa", type=str, help="Causa raiz identificada pela engenharia.")
    parser.add_argument("--passos", type=str, help="Passos de solução separados por '|'.")
    parser.add_argument(
        "--auto-ensinar",
        action="store_true",
        help="Se o código for desconhecido, aplica resolução de engenharia automática e retreina logo.",
    )
    parser.add_argument(
        "--testar-reincidencia",
        action="store_true",
        help="Após aprender um código novo, reenvia o mesmo evento para comprovar deteção automática.",
    )
    args = parser.parse_args()

    ctx = carregar_contexto_producao()
    if not args.codigo:
        _loop_interativo(ctx)
        return

    ts = datetime.now(timezone.utc).strftime("%Y%m%d%H%M%S")
    evento = {
        "evento_id": f"LIVE-{args.codigo}-{ts}",
        "timestamp": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "servidor_id": "srv-gaia-08",
        "utilizador_final": args.utilizador,
        "hora_atualizacao": args.hora,
        "dia_semana": args.dia,
        "utilizacao_ram": args.ram,
        "carga_cpu": args.cpu,
        "freq_warnings_logs": args.warnings,
        "codigo_log": str(args.codigo),
        "mensagem_log": f"EVENT [live-agent] Ocorrência código {args.codigo}.",
    }

    resolucao: dict[str, Any] | None = None
    if args.titulo or args.passos or args.causa:
        padrao = construir_resolucao_padrao(str(args.codigo), estado_confirmado=1)
        passos = (
            [f"{idx}. {p.strip()}" for idx, p in enumerate(args.passos.split("|"), start=1) if p.strip()]
            if args.passos
            else padrao["passos_solucao"]
        )
        resolucao = {
            "estado_confirmado": 1,
            "titulo": args.titulo or padrao["titulo"],
            "severidade": "ALTA",
            "causa_raiz": args.causa or padrao["causa_raiz"],
            "mensagem_utilizador_final": (
                f"Identificámos um erro conhecido ({args.titulo or padrao['titulo']}, Código {args.codigo}). "
                "Siga os passos abaixo:"
            ),
            "passos_solucao": passos,
        }

    res = processar_e_aprender_automaticamente(
        ctx,
        evento,
        resolucao_engenharia=resolucao,
        interactive=(resolucao is None and not args.auto_ensinar),
        auto_ensinar=args.auto_ensinar,
    )

    if args.testar_reincidencia and res["retreino"] is not None:
        print("\n=== TESTE DE REINCIDÊNCIA APÓS APRENDIZAGEM ===")
        ev_rep = dict(evento)
        ev_rep["evento_id"] = f"{evento['evento_id']}-REINCIDENTE"
        processar_e_aprender_automaticamente(ctx, ev_rep, interactive=False)


if __name__ == "__main__":
    main()
