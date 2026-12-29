"""Demonstração em fluxo contínuo baseada nos logs reais de `data/logs_servidor.csv`.

Lê o ficheiro `logs_servidor.csv` linha a linha (sem dados hardcoded) e envia cada
registo para o agente `LogMonitorAI`:
- Logs normais / baixo risco: passam discretamente para auditoria SHA-256.
- Erros conhecidos (ex.: 204, 307, 409 com risco >= limiar CV): mostra o diagnóstico
  XAI local e a solução enviada ao utilizador final, pausando para explicação.
- Erro ou anomalia desconhecida (ex.: código 999 ou pico de RAM sem código): suspende
  a automação, alerta a engenharia com razões XAI, guarda em `unknown_logs_queue.jsonl`
  e permite executar o ciclo Human-in-the-Loop (HITL) ao vivo para ensinar o modelo.
- Caso o intervalo lido não contenha erros nem anomalias, conclui a leitura e reporta
  que toda a janela analisada operou normalmente.

Modos de utilização:
    python demo.py                      # Lê `logs_servidor.csv` do início (modo interativo)
    python demo.py --auto               # Corre sem pausas sobre os primeiros 50 logs do CSV
    python demo.py --limite 4           # Lê só 4 logs (útil para demonstrar janela sem erros)
    python demo.py --inicio 6 --limite 10  # Lê a partir da linha 6 do CSV
    python demo.py --parar-no-primeiro  # Para assim que encontrar o 1.º erro/desconhecido
    python demo.py --do-zero            # Re-treina todo o pipeline (`src.main`) antes da demo
    python demo.py --reset              # Repõe a Base de Conhecimento e filas ao Estado 0
"""

from __future__ import annotations

# ==============================================================================
# IMPORTAÇÕES E DEPENDÊNCIAS
# ==============================================================================
import argparse  # O que faz: lê as flags da linha de comandos (--auto, --limite, --reset, etc.)
import json      # O que faz: lê o ficheiro JSON com métricas, limiar CV e metadados XAI
import time      # O que faz: cria pequenas pausas entre linhas para visualizar o stream ao vivo
from pathlib import Path  # De onde vem: biblioteca padrão | O que faz: manipula caminhos no disco
from typing import Any    # O que faz: anotações de tipos genéricos

import joblib        # O que faz: carrega o modelo Random Forest (.joblib) treinado por src/main.py
import pandas as pd  # O que faz: lê os registos reais do ficheiro data/logs_servidor.csv

# De onde vem: config/settings.py — caminhos oficiais, semente fixa e limites da zona cinzenta
from config.settings import (
    AUDIT_LOG_PATH,       # Caminho do registo de auditoria SHA-256 (outputs/metrics/monitor_audit.jsonl)
    BEST_MODEL_PATH,      # Caminho do modelo Random Forest guardado (outputs/models/best_model.joblib)
    DATASET_PATH,         # Caminho do dataset real usado na demo (data/logs_servidor.csv)
    HUMAN_RESOLVED_PATH,  # Caminho do histórico validado de resoluções humanas (HITL)
    KNOWLEDGE_BASE_PATH,  # Caminho da Base de Conhecimento JSON com soluções conhecidas
    METRICS_DIR,          # Pasta onde está guardado o experiment_summary.json
    RANDOM_SEED,          # Semente fixa (42) para que o retreino seja sempre reproduzível
    UNKNOWN_LOGS_PATH,    # Fila JSONL onde ficam guardados os logs desconhecidos para análise humana
    ZONA_INCERTEZA_MAX,   # Limite superior da zona cinzenta (0.65)
    ZONA_INCERTEZA_MIN,   # Limite inferior da zona cinzenta (0.35)
)

# De onde vem: módulos da pasta src/ — componentes principais do LogSentinel IA
from src.human_retraining import CicloRetreinoHumano  # Orquestra validação anti-poisoning + retreino + Quality Gate
from src.knowledge_base import KnowledgeBase          # Gere o catálogo JSON de códigos e soluções conhecidas
from src.main import executar_pipeline_completo       # Permite re-treinar tudo de raiz se --do-zero for pedido
from src.monitor_engine import LogMonitorAI           # Motor que calcula probabilidade de falha, XAI e ação

# O que faz: aponta para o resumo JSON exportado pela pipeline principal
# De onde vem: METRICS_DIR (config/settings.py)
# Porquê: guarda o limiar ótimo em CV (0.30), os melhores hiperparâmetros e as referências XAI
SUMMARY_PATH: Path = METRICS_DIR / "experiment_summary.json"

# Porquê: no modo --auto lemos por omissão 50 linhas reais do CSV (cobre normais, 999 desconhecido,
# 307/204 conhecidos, pico 100 e reincidência aprendida do 999 na linha 41 sem imprimir 1500 linhas)
AUTO_DEFAULT_LIMITE: int = 50


# ==============================================================================
# FUNÇÕES AUXILIARES DE INTERFACE E PREPARAÇÃO DO AMBIENTE
# ==============================================================================
def _imprimir_titulo(titulo: str, subtitulo: str) -> None:
    # O que faz: imprime uma barra visual de separação para organizar cada fase no terminal
    barra = "=" * 78
    print(f"\n{barra}")
    print(f" {titulo} — {subtitulo}")
    print(barra)


def _perguntar_continuar(auto: bool, mensagem: str = "ENTER para continuar a ler | 'q' para terminar") -> bool:
    # De onde vem: `auto` vem da flag --auto
    # O que faz: pausa em apresentações ao vivo e devolve False se o utilizador quiser parar ('q')
    if auto:
        return True
    resp = input(f"\n[DEMO] {mensagem}: ").strip().lower()
    return resp not in ("q", "sair", "quit")


def repor_estado_inicial() -> KnowledgeBase:
    """Repõe a Base de Conhecimento e limpa filas temporárias para iniciar a demo do 0."""
    # O que faz: repõe a KB para apenas os 3 códigos iniciais (204, 307, 409)
    # Porquê: garante que qualquer código não catalogado no CSV (ex.: 999) começa mesmo desconhecido
    kb = KnowledgeBase(KNOWLEDGE_BASE_PATH)
    kb.reset_inicial()

    # O que faz: limpa a fila de desconhecidos e o histórico de auditoria antes de ler o CSV
    for caminho in (UNKNOWN_LOGS_PATH, AUDIT_LOG_PATH):
        caminho.parent.mkdir(parents=True, exist_ok=True)
        caminho.write_text("", encoding="utf-8")

    # O que faz: apaga o ficheiro de resoluções humanas de sessões anteriores, se existir
    if HUMAN_RESOLVED_PATH.exists():
        HUMAN_RESOLVED_PATH.unlink()

    return kb


def _carregar_ou_treinar_artefactos(do_zero: bool) -> tuple[Any, dict[str, Any]]:
    """Garante modelo base treinado, metadados XAI e limiar ótimo CV disponíveis."""
    # O que faz: se faltar algum artefacto ou se --do-zero for passado, executa src/main.py primeiro
    if do_zero or not BEST_MODEL_PATH.exists() or not SUMMARY_PATH.exists() or not DATASET_PATH.exists():
        print("\n[FASE 0] A executar pipeline completa de raiz (dados, 5-Fold CV, teste N=300)...")
        executar_pipeline_completo()

    # De onde vem: ficheiros persistidos no disco em outputs/models/ e outputs/metrics/
    modelo = joblib.load(BEST_MODEL_PATH)
    summary = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
    return modelo, summary


def _carregar_logs_csv(caminho_csv: Path, inicio: int, limite: int | None) -> tuple[pd.DataFrame, int]:
    """Carrega os registos reais do ficheiro CSV a partir da linha indicada (`inicio`)."""
    # Porquê: valida existência do ficheiro antes de tentar ler
    if not caminho_csv.exists():
        raise FileNotFoundError(f"Ficheiro de logs não encontrado: {caminho_csv}")

    # De onde vem: `caminho_csv` é por omissão `data/logs_servidor.csv` (1500 registos reais)
    # Porquê `dtype={"codigo_log": str}`: mantém códigos como texto ("204", "999") sem converter a int
    df_total = pd.read_csv(caminho_csv, dtype={"codigo_log": str})
    total_csv = len(df_total)

    # Converte `inicio` (1-indexado para o utilizador) para índice Python (0-indexado)
    idx_inicio = max(0, inicio - 1)
    if idx_inicio >= total_csv:
        raise ValueError(f"A linha inicial ({inicio}) ultrapassa o total de {total_csv} registos do CSV.")

    # O que faz: recorta apenas a janela pedida (ou tudo até ao fim se limite for None ou 0)
    df_janela = df_total.iloc[idx_inicio:]
    if limite is not None and limite > 0:
        df_janela = df_janela.head(limite)

    return df_janela, total_csv


# ==============================================================================
# FASE HITL (ANÁLISE HUMANA E RETREINO COM QUALITY GATE)
# ==============================================================================
def _construir_resolucao_humana(auto: bool, evento: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Constrói a solução humana para o código real lido do CSV (automática em --auto ou escrita ao vivo)."""
    # De onde vem: os campos vêm diretamente da linha atual de `logs_servidor.csv` (nada hardcoded)
    codigo = str(evento["codigo_log"])
    mensagem_original = str(evento.get("mensagem_log", "Anomalia detetada no servidor."))

    titulo_padrao = f"Anomalia Catalogada pela Engenharia (Código {codigo})"
    severidade_padrao = "ALTA"
    causa_padrao = (
        f"Assinatura detetada no log '{mensagem_original}' sob sobrecarga operacional "
        f"(RAM {evento['utilizacao_ram']}%, CPU {evento['carga_cpu']}%, {evento['freq_warnings_logs']} warnings)."
    )
    passos_padrao = [
        "1. Verificar os processos com maior consumo no servidor afetado.",
        "2. Recolher diagnóstico e reiniciar de forma controlada o serviço associado ao alerta.",
        "3. Monitorizar durante 2 minutos se a RAM, CPU e taxa de warnings estabilizam.",
    ]

    if not auto:
        print(f"\n[EQUIPA HUMANA] Análise do evento real {evento['evento_id']} (Código {codigo}):")
        print(f"  Mensagem original : {mensagem_original}")

        titulo_custom = input(f"  Título do erro [ENTER = {titulo_padrao}]: ").strip()
        if titulo_custom:
            titulo_padrao = titulo_custom

        # Porquê: obriga o apresentador a escrever a causa raiz que identificou ou optar por 'padrao'
        while True:
            causa_custom = input("  Causa raiz identificada por si (ou 'padrao' p/ sugestão): ").strip()
            if causa_custom.lower() in ("padrao", "padrão"):
                break
            if causa_custom:
                causa_padrao = causa_custom
                break
            print("  ! Escreva a causa raiz identificada (ou escreva 'padrao').")

        sev_custom = input(f"  Severidade (BAIXA / MEDIA / ALTA / CRITICA) [ENTER = {severidade_padrao}]: ").strip().upper()
        if sev_custom:
            severidade_padrao = sev_custom

        print("  Passos de solução para enviar ao utilizador final:")
        passo_1 = input("    Passo 1 [ENTER = usar 3 passos sugeridos]: ").strip()
        if passo_1:
            passos_custom = [passo_1 if passo_1.startswith("1.") else f"1. {passo_1}"]
            for num in (2, 3):
                p_extra = input(f"    Passo {num} (opcional, ENTER para terminar): ").strip()
                if not p_extra:
                    break
                passos_custom.append(p_extra if p_extra.startswith(f"{num}.") else f"{num}. {p_extra}")
            passos_padrao = passos_custom

    # Devolve no formato exigido por `CicloRetreinoHumano.executar_ciclo_retreino`
    return {
        codigo: {
            "estado_confirmado": 1,
            "titulo": titulo_padrao,
            "severidade": severidade_padrao,
            "causa_raiz": causa_padrao,
            "mensagem_utilizador_final": (
                f"Detetámos uma falha conhecida analisada pela nossa equipa técnica (Código {codigo}). "
                "Siga os passos recomendados abaixo:"
            ),
            "passos_solucao": passos_padrao,
        }
    }


def _executar_retreino_hitl(
    monitor: LogMonitorAI,
    kb: KnowledgeBase,
    best_rf_params: dict[str, Any],
    evento: dict[str, Any],
    auto: bool,
) -> dict[str, Any]:
    """Recolhe a análise humana do log real, retreina a Random Forest e aplica o Quality Gate."""
    codigo = str(evento["codigo_log"])
    # O que faz: instancia o gestor HITL ligado à KB ativa e às filas JSONL/CSV
    ciclo = CicloRetreinoHumano(
        knowledge_base=kb,
        unknown_logs_path=UNKNOWN_LOGS_PATH,
        human_resolved_path=HUMAN_RESOLVED_PATH,
    )
    pendentes = ciclo.ler_fila_pendentes()
    print(f"\n  [HITL] Fila pendente ({UNKNOWN_LOGS_PATH.name}): {len(pendentes)} registo(s)")

    # O que faz: lê a solução humana referente ao código real do CSV e carrega o corpus histórico base
    resolucoes = _construir_resolucao_humana(auto=auto, evento=evento)
    df_historico = pd.read_csv(DATASET_PATH, dtype={"codigo_log": str})

    # O que faz: valida anti-poisoning, gera 18 variações, retreina a RF e avalia Recall CV + out-of-fold
    rt = ciclo.executar_ciclo_retreino(
        df_historico=df_historico,
        resolucoes_humanas=resolucoes,
        best_rf_params=best_rf_params,
        seed=RANDOM_SEED,
    )
    # Porquê: hot-swap imediato para que os próximos registos do próprio CSV já beneficiem do novo modelo
    monitor.atualizar_modelo(rt["modelo_retreinado"])
    sol_gravada = kb.obter_solucao(codigo)

    print("\n  [RETREINO HITL CONCLUÍDO]")
    print(f"  Quality Gate aprovado : {rt['aprovado_quality_gate']}")
    print(f"  Códigos aprendidos    : {rt['codigos_aprendidos']} (+{rt['n_registos_adicionados_treino']} registos)")
    print(f"  Recall 5-Fold CV      : {rt['recall_cv_antes']:.4f} -> {rt['recall_cv_depois']:.4f}")
    print(f"  Cobertura novo código : {rt['cobertura_novos_antes']:.0%} -> {rt['cobertura_novos_depois']:.0%}")
    if sol_gravada:
        print(f"  Causa raiz gravada    : {sol_gravada['causa_raiz']}")
    print(f"  KB atualizada         : {kb.listar_codigos()}")
    return rt


def _escolher_acao_desconhecido(auto: bool, codigo: str) -> str:
    """Decide o próximo passo quando surge um erro/anomalia fora da Base de Conhecimento."""
    # Em modo --auto: se for um código de evento específico (ex.: 999) aprende logo via HITL;
    # se for código '100' (anomalia de telemetria sem código de erro), apenas regista e segue o stream
    if auto:
        return "hitl" if codigo != "100" else "continuar"

    if codigo == "100":
        print("    [NOTA] Código '100' indica anomalia silenciosa de recursos (sem código de erro próprio).")
        return "continuar" if _perguntar_continuar(False, "ENTER para continuar a ler o CSV | 'q' para terminar") else "sair"

    while True:
        escolha = input(
            f"\n[DECISÃO HITL] Código '{codigo}' é desconhecido. "
            "[ENTER/h = Ensinar à IA agora | c = Só continuar leitura | q = Sair]: "
        ).strip().lower()
        if escolha in ("", "h", "hitl"):
            return "hitl"
        if escolha in ("c", "continuar"):
            return "continuar"
        if escolha in ("q", "sair", "quit"):
            return "sair"
        print("  ! Opção inválida. Use ENTER/'h', 'c' ou 'q'.")


# ==============================================================================
# MOTOR PRINCIPAL DA DEMONSTRAÇÃO SOBRE `data/logs_servidor.csv`
# ==============================================================================
def executar_demo(
    auto: bool = False,
    do_zero: bool = False,
    limite: int | None = None,
    inicio: int = 1,
    caminho_csv: Path = DATASET_PATH,
    parar_no_primeiro: bool = False,
    velocidade: float | None = None,
) -> dict[str, Any]:
    """Lê sequencialmente `logs_servidor.csv` e classifica cada log até encontrar erros ou terminar a janela."""
    _imprimir_titulo("ESTADO 0", f"Monitor Contínuo LogSentinel IA sobre {caminho_csv.name}")
    # O que faz: carrega o modelo campeão + estatísticas e repõe a KB para o estado inicial limpo
    modelo, summary = _carregar_ou_treinar_artefactos(do_zero=do_zero)
    kb = repor_estado_inicial()

    # De onde vem: `summary` vem de outputs/metrics/experiment_summary.json
    limiar_cv = float(summary["otimizacao_limiar_cv"]["melhor_limiar_f2"])  # Limiar ótimo 0.30 (F2-Score)
    xai_info = summary["xai"]                                                # Medianas e importâncias XAI
    best_rf_params = summary["melhores_hiperparametros"]["Random Forest"]    # Hiperparâmetros ótimos do GridSearch

    # O que faz: no modo --auto usa janela padrão de 50 linhas se o utilizador não fixar --limite
    limite_efetivo = limite if limite is not None else (AUTO_DEFAULT_LIMITE if auto else None)
    df_stream, total_csv = _carregar_logs_csv(caminho_csv=caminho_csv, inicio=inicio, limite=limite_efetivo)

    # O que faz: cria o monitor em tempo real com modelo + KB inicial + limiar CV + zona cinzenta
    monitor = LogMonitorAI(
        model=modelo,
        knowledge_base=kb,
        xai_info=xai_info,
        limiar_decisao=limiar_cv,
        zona_incerteza=(ZONA_INCERTEZA_MIN, ZONA_INCERTEZA_MAX),
        unknown_logs_path=UNKNOWN_LOGS_PATH,
        audit_log_path=AUDIT_LOG_PATH,
    )

    print(f"Fonte real de logs    : {caminho_csv} ({total_csv} registos no ficheiro)")
    print(f"Janela a analisar     : a partir da linha {inicio} | limite={len(df_stream)} registo(s)")
    print(f"Modelo ativo          : Random Forest regularizada ({BEST_MODEL_PATH.name})")
    print(f"Limiar operacional CV : {limiar_cv:.2f} (otimizado para Recall/F2 em 5-Fold CV)")
    print(f"Códigos na KB inicial : {kb.listar_codigos()}")

    if not _perguntar_continuar(auto, f"ENTER para começar a ler {caminho_csv.name} | 'q' para cancelar"):
        return {"lidos": 0, "normais": 0, "conhecidos": 0, "desconhecidos": 0, "aprendidos": 0, "reincidencias": 0}

    _imprimir_titulo("LEITURA EM TEMPO REAL", f"A analisar logs reais de {caminho_csv.name}")

    # O que faz: contadores reais observados durante o percurso sequencial pelo CSV
    stats = {"lidos": 0, "normais": 0, "conhecidos": 0, "desconhecidos": 0, "aprendidos": 0, "reincidencias": 0}
    codigos_aprendidos_sessao: set[str] = set()
    # Porquê: atraso visual ligeiro em modo interativo permite acompanhar o scroll em aula
    atraso = velocidade if velocidade is not None else (0.0 if auto else 0.15)

    for pos, (_, row) in enumerate(df_stream.iterrows(), start=1):
        if atraso > 0:
            time.sleep(atraso)

        # Converte a linha real do Pandas DataFrame num dicionário de evento
        ev = row.to_dict()
        # Importante: nunca passa `estado_servidor` ao modelo (`LogMonitorAI` só lê FEATURE_COLUMNS)
        res = monitor.processar_evento(ev)
        stats["lidos"] += 1

        linha_csv = int(inicio + pos - 1)
        prefixo = (
            f"[Linha {linha_csv:04d}/{total_csv:04d}] {ev['evento_id']} | {ev['servidor_id']} | "
            f"Cod={res['codigo_log']} | RAM={ev['utilizacao_ram']:.1f}% CPU={ev['carga_cpu']:.1f}% "
            f"Warn={ev['freq_warnings_logs']} | Risco={res['prob_falha']:.1%}"
        )

        # RAMO 1 — Log normal ou risco abaixo do limiar CV -> regista auditoria sem interromper
        if res["acao"] == "OPERACAO_NORMAL_MONITORIZADA":
            stats["normais"] += 1
            print(f"{prefixo} -> [NORMAL] Auditoria registada")
            continue

        # RAMO 2 — Erro conhecido na Base de Conhecimento com risco >= limiar CV -> auto-resolvido
        if res["acao"] == "SOLUCAO_ENVIADA_UTILIZADOR_FINAL":
            stats["conhecidos"] += 1
            if res["codigo_log"] in codigos_aprendidos_sessao:
                stats["reincidencias"] += 1
                etiqueta = "REINCIDÊNCIA APRENDIDA -> AUTO-RESOLVIDO!"
            else:
                etiqueta = "ERRO CONHECIDO -> SOLUÇÃO ENVIADA"

            print(f"\n>>> {prefixo} -> [{etiqueta}]")
            sol = kb.obter_solucao(res["codigo_log"])
            if sol:
                print(f"    Causa raiz (KB) : {sol['causa_raiz']} (Severidade: {sol['severidade']})")
            print("    --- Mensagem enviada ao utilizador final ---")
            for linha in res["notificacao_utilizador_final"].splitlines():
                print(f"    {linha}")
            print("-" * 78)

            if parar_no_primeiro:
                print("[PARAGEM] 1.º erro conhecido encontrado no CSV (--parar-no-primeiro).")
                break
            if not _perguntar_continuar(auto):
                break
            continue

        # RAMO 3 — Erro desconhecido ou anomalia na zona cinzenta -> suspende e alerta engenharia
        stats["desconhecidos"] += 1
        print(f"\n>>> {prefixo} -> [ERRO DESCONHECIDO / ANOMALIA! AUTOMAÇÃO SUSPENSA]")
        print(f"    Utilizador final : {res['notificacao_utilizador_final']}")
        print(f"    Alerta engenharia: {res['notificacao_equipa_humana']}")
        print(f"    Guardado em fila : {UNKNOWN_LOGS_PATH}")

        if parar_no_primeiro:
            print("[PARAGEM] 1.º erro/anomalia desconhecida encontrada no CSV (--parar-no-primeiro).")
            break

        decisao = _escolher_acao_desconhecido(auto=auto, codigo=res["codigo_log"])
        if decisao == "sair":
            break
        if decisao == "hitl":
            _executar_retreino_hitl(
                monitor=monitor,
                kb=kb,
                best_rf_params=best_rf_params,
                evento=ev,
                auto=auto,
            )
            codigos_aprendidos_sessao.add(res["codigo_log"])
            stats["aprendidos"] += 1
            if not _perguntar_continuar(auto, "Modelo atualizado! ENTER para continuar a ler o CSV | 'q' para sair"):
                break

    # Resumo final — esclarece se foram detetados erros ou se nenhum erro surgiu na janela lida
    _imprimir_titulo("RESUMO DA LEITURA REAL DO CSV", "Análise concluída")
    print(f"Ficheiro analisado               : {caminho_csv}")
    print(f"Logs lidos                       : {stats['lidos']}")
    print(f"Operação normal (sem incómodo)   : {stats['normais']}")
    print(f"Erros conhecidos resolvidos      : {stats['conhecidos']} (reincidências aprendidas: {stats['reincidencias']})")
    print(f"Erros/anomalias desconhecidas    : {stats['desconhecidos']} (aprendidos via HITL: {stats['aprendidos']})")
    if stats["conhecidos"] == 0 and stats["desconhecidos"] == 0:
        print("Resultado                        : Nenhum erro conhecido nem desconhecido foi detetado nesta janela.")
    print(f"Códigos na KB final              : {kb.listar_codigos()}")
    print(f"Auditoria SHA-256 gravada em     : {AUDIT_LOG_PATH}")
    print("\n[FIM DA DEMO] Para repor ao Estado 0 antes da próxima execução: python demo.py --reset\n")
    return stats


def main() -> None:
    # O que faz: configura os parâmetros aceites na linha de comandos para testar qualquer cenário do CSV
    parser = argparse.ArgumentParser(
        description="Demonstração em fluxo real sobre data/logs_servidor.csv do LogSentinel IA."
    )
    parser.add_argument("--auto", action="store_true", help="Executa sem pausas interativas (por omissão lê 50 linhas).")
    parser.add_argument(
        "--limite", "--csv", dest="limite", type=int, default=None, metavar="N",
        help="Número máximo de logs a ler do CSV (0 = ler todo o ficheiro).",
    )
    parser.add_argument("--inicio", type=int, default=1, metavar="K", help="Linha inicial do CSV (1-indexada; padrão: 1).")
    parser.add_argument(
        "--ficheiro", type=Path, default=DATASET_PATH,
        help="Caminho alternativo de CSV com a mesma estrutura (padrão: data/logs_servidor.csv).",
    )
    parser.add_argument(
        "--parar-no-primeiro", action="store_true",
        help="Para imediatamente assim que encontra o 1.º erro conhecido ou desconhecido no CSV.",
    )
    parser.add_argument(
        "--velocidade", type=float, default=None, metavar="SEG",
        help="Pausa em segundos por linha lida no modo interativo (padrão: 0.15s).",
    )
    parser.add_argument("--do-zero", action="store_true", help="Re-executa o treino completo (src.main) antes da leitura.")
    parser.add_argument("--reset", action="store_true", help="Repõe apenas a KB e filas pendentes ao Estado 0 e termina.")
    args = parser.parse_args()

    # Porquê: encaminha para reposição de estado ou execução real linha a linha sobre o CSV
    if args.reset:
        kb = repor_estado_inicial()
        print(f"[RESET] Estado 0 reposto. Códigos base na KB: {kb.listar_codigos()}")
        return

    executar_demo(
        auto=args.auto,
        do_zero=args.do_zero,
        limite=args.limite,
        inicio=args.inicio,
        caminho_csv=args.ficheiro,
        parar_no_primeiro=args.parar_no_primeiro,
        velocidade=args.velocidade,
    )


if __name__ == "__main__":
    main()
