"""Demonstração em fluxo contínuo baseada nos logs reais de `data/logs_servidor.csv`.

Fluxo operacional completo em 4 fases (sem dados hardcoded):
1. Leitura contínua de `data/logs_servidor.csv`:
   - Logs normais / baixo risco: passam discretamente para auditoria SHA-256.
   - Erros conhecidos (ex.: 204, 307, 409 com risco >= limiar CV): mostra logo o
     diagnóstico XAI e envia a solução ao utilizador final.
   - Erros/anomalias desconhecidas (ex.: código 999 ou anomalia de recursos sem código):
     não inventa solução; alerta a engenharia, guarda o log na fila
     `unknown_logs_queue.jsonl` e continua a ler o resto dos logs.
2. Resumo final dos desconhecidos: lista todos os códigos/eventos guardados na fila.
3. Intervenção dos administradores / engenheiros (HITL no final): recolhe as
   classificações e soluções para os códigos desconhecidos, valida anti-poisoning,
   retreina a Random Forest em lote e aplica o Quality Gate.
4. Revalidação pós-aprendizagem: demonstra como os mesmos logs antes desconhecidos
   passam a ser reconhecidos e resolvidos automaticamente após o retreino.

Modos de utilização:
    python demo.py                      # Lê 60 logs reais do CSV e pede HITL no final
    python demo.py --auto               # Executa tudo sem pausas interativas
    python demo.py --limite 4           # Lê só 4 logs (janela sem desconhecidos)
    python demo.py --limite 0           # Lê todos os 1500 logs do CSV do início ao fim
    python demo.py --inicio 61          # Começa na linha 61 do CSV
    python demo.py --do-zero            # Re-treina todo o pipeline (`src.main`) antes da demo
    python demo.py --reset              # Repõe a Base de Conhecimento e filas ao Estado 0
"""

from __future__ import annotations

# ==============================================================================
# IMPORTAÇÕES E DEPENDÊNCIAS
# ==============================================================================
import argparse  # O que faz: lê as opções passadas no terminal (--auto, --limite, --reset, etc.)
import json      # O que faz: lê o ficheiro JSON com métricas, limiar CV e referências XAI
import tempfile  # O que faz: cria diretório temporário limpo para validar pós-HITL sem sujar a fila
import time      # O que faz: cria um pequeno atraso visual entre linhas lidas ao vivo
from collections import defaultdict  # O que faz: agrupa os logs desconhecidos guardados por codigo_log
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
from src.human_retraining import CicloRetreinoHumano  # Orquestra fila pendente + anti-poisoning + retreino + Quality Gate
from src.knowledge_base import KnowledgeBase          # Gere o catálogo JSON de códigos e soluções conhecidas
from src.main import executar_pipeline_completo       # Permite re-treinar tudo de raiz se --do-zero for pedido
from src.monitor_engine import LogMonitorAI           # Motor que calcula probabilidade de falha, XAI e ação

# O que faz: aponta para o resumo JSON exportado pela pipeline principal
# De onde vem: METRICS_DIR (config/settings.py)
# Porquê: guarda o limiar ótimo em CV (0.30), os melhores hiperparâmetros e as referências XAI
SUMMARY_PATH: Path = METRICS_DIR / "experiment_summary.json"

# Porquê: 60 linhas reais de data/logs_servidor.csv cobrem operação normal, os 3 códigos
# conhecidos base (204, 307, 409) e vários eventos desconhecidos (999 x3 + pico 100) em ~4s
DEFAULT_LIMITE: int = 60


# ==============================================================================
# FUNÇÕES AUXILIARES DE INTERFACE E PREPARAÇÃO DO AMBIENTE
# ==============================================================================
def _imprimir_titulo(titulo: str, subtitulo: str) -> None:
    # O que faz: imprime uma barra visual de separação para organizar cada fase no terminal
    barra = "=" * 78
    print(f"\n{barra}")
    print(f" {titulo} — {subtitulo}")
    print(barra)


def repor_estado_inicial() -> KnowledgeBase:
    """Repõe a Base de Conhecimento e limpa filas temporárias para iniciar a demo do 0."""
    # O que faz: repõe a KB para apenas os 3 códigos iniciais (204, 307, 409)
    # Porquê: garante que códigos não catalogados no CSV (ex.: 999) entram mesmo como desconhecidos
    kb = KnowledgeBase(KNOWLEDGE_BASE_PATH)
    kb.reset_inicial()

    # O que faz: limpa a fila de desconhecidos e o histórico de auditoria antes da leitura do CSV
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


def _carregar_logs_csv(caminho_csv: Path, inicio: int, limite: int) -> tuple[pd.DataFrame, int]:
    """Carrega os registos reais do ficheiro CSV a partir da linha indicada (`inicio`)."""
    # Porquê: valida existência do ficheiro antes de tentar ler
    if not caminho_csv.exists():
        raise FileNotFoundError(f"Ficheiro de logs não encontrado: {caminho_csv}")

    # De onde vem: `caminho_csv` é por omissão `data/logs_servidor.csv` (1500 registos reais)
    # Porquê `dtype={"codigo_log": str}`: mantém códigos como texto ("204", "999") sem converter a int
    df_total = pd.read_csv(caminho_csv, dtype={"codigo_log": str})
    total_csv = len(df_total)

    # Converte `inicio` (1-indexado) para índice Python (0-indexado)
    idx_inicio = max(0, inicio - 1)
    if idx_inicio >= total_csv:
        raise ValueError(f"A linha inicial ({inicio}) ultrapassa o total de {total_csv} registos do CSV.")

    # O que faz: recorta a janela pedida (`limite == 0` significa ler tudo até ao fim do ficheiro)
    df_janela = df_total.iloc[idx_inicio:]
    if limite > 0:
        df_janela = df_janela.head(limite)

    return df_janela, total_csv


# ==============================================================================
# FASE 2 & FASE 3 — AGRUPAMENTO DE DESCONHECIDOS E DADOS FORNECIDOS PELOS ADMINS
# ==============================================================================
def _agrupar_pendentes_por_codigo(pendentes: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    """Agrupa os eventos desconhecidos guardados na fila por `codigo_log`."""
    # De onde vem: `pendentes` vem de `CicloRetreinoHumano.ler_fila_pendentes()` (unknown_logs_queue.jsonl)
    # Porquê: numa leitura longa o mesmo código inédito pode aparecer várias vezes; o admin
    # analisa e responde uma única vez por código distinto em vez de repetir para cada ocorrência
    grupos: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for reg in pendentes:
        grupos[str(reg["codigo_log"])].append(reg)
    return dict(grupos)


def _apresentar_resumo_desconhecidos(grupos: dict[str, list[dict[str, Any]]]) -> None:
    """Mostra aos administradores/engenheiros exatamente o que não era conhecido no final do stream."""
    total = sum(len(lista) for lista in grupos.values())
    _imprimir_titulo(
        "FASE 2 — DESCONHECIDOS",
        f"Logs guardados em {UNKNOWN_LOGS_PATH.name} à espera dos engenheiros",
    )
    print(f"Total de registos guardados : {total} | Códigos distintos: {list(grupos.keys())}\n")

    for idx, (codigo, lista) in enumerate(grupos.items(), start=1):
        eventos_ids = [str(r.get("evento_id")) for r in lista]
        max_ram = max(float(r["utilizacao_ram"]) for r in lista)
        max_cpu = max(float(r["carga_cpu"]) for r in lista)
        max_warn = max(int(r["freq_warnings_logs"]) for r in lista)
        exemplo = lista[0]
        print(f"  [{idx}] Código '{codigo}' — {len(lista)} ocorrência(s) | Eventos: {eventos_ids}")
        print(f"      Mensagem exemplo : {exemplo.get('mensagem_log', '')}")
        print(f"      Picos detetados  : RAM até {max_ram:.1f}% | CPU até {max_cpu:.1f}% | Warnings até {max_warn}")
        print(f"      Motivo escalado  : {exemplo.get('motivo_escalamento', '')}")
        if codigo == "100":
            print("      Observação       : Código '100' sem erro próprio; pode ser usado só para reforçar o treino.")
        print()


def _recolher_dados_admin_para_codigo(
    auto: bool,
    codigo: str,
    lista_eventos: list[dict[str, Any]],
) -> dict[str, Any] | None:
    """Recolhe do administrador/engenheiro a etiqueta e solução para um código desconhecido."""
    exemplo = lista_eventos[0]
    mensagem_original = str(exemplo.get("mensagem_log", "Anomalia detetada no servidor."))

    # Caso especial — Código '100': evento marcado como anomalia de telemetria sem código de erro específico
    # Porquê: não adicionamos '100' como erro na KB, mas o admin pode confirmar (1/0) para reforçar o modelo
    if codigo == "100":
        if auto:
            return {"estado_confirmado": 1, "passos_solucao": []}
        while True:
            resp = input(
                f"[ADMIN] Anomalia de recursos com código '100' ({len(lista_eventos)} registo(s)): "
                "reforçar treino? [ENTER/1 = Falha real | 0 = Falso alarme | n = Ignorar]: "
            ).strip().lower()
            if resp in ("", "1"):
                return {"estado_confirmado": 1, "passos_solucao": []}
            if resp == "0":
                return {"estado_confirmado": 0, "passos_solucao": []}
            if resp in ("n", "nao", "não"):
                return None
            print("  ! Opção inválida. Use ENTER/'1', '0' ou 'n'.")

    # Caso padrão — Código de erro inédito fora da Base de Conhecimento (ex.: '999')
    titulo_padrao = f"Anomalia Catalogada pela Engenharia (Código {codigo})"
    severidade_padrao = "ALTA"
    causa_padrao = (
        f"Assinatura detetada no log '{mensagem_original}' "
        f"(ex.: RAM {exemplo['utilizacao_ram']}%, CPU {exemplo['carga_cpu']}%, {exemplo['freq_warnings_logs']} warnings)."
    )
    passos_padrao = [
        "1. Verificar os processos com maior consumo no servidor afetado.",
        "2. Recolher diagnóstico e reiniciar de forma controlada o serviço associado ao alerta.",
        "3. Monitorizar durante 2 minutos se a RAM, CPU e taxa de warnings estabilizam.",
    ]

    if auto:
        return {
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

    # Pergunta interativamente ao admin/engenheiro se quer ensinar este código agora
    while True:
        quer_ensinar = input(
            f"[ADMIN] Código desconhecido '{codigo}' ({len(lista_eventos)} ocorrência(s)). "
            "Ensinar este código à IA agora? [ENTER/s = Sim | n = Ignorar]: "
        ).strip().lower()
        if quer_ensinar in ("n", "nao", "não"):
            return None
        if quer_ensinar in ("", "s", "sim"):
            break
        print("  ! Responda com ENTER/'s' ou 'n'.")

    while True:
        est_txt = input(
            f"  Classificação confirmada para '{codigo}' [ENTER/1 = Falha real | 0 = Falso alarme]: "
        ).strip()
        if est_txt in ("", "1"):
            estado_confirmado = 1
            break
        if est_txt == "0":
            estado_confirmado = 0
            break
        print("  ! Introduza '1' (falha real) ou '0' (falso alarme).")

    # Se o admin confirmar que foi falso alarme (0), reforça o treino sem criar solução na KB
    if estado_confirmado == 0:
        return {"estado_confirmado": 0, "passos_solucao": []}

    titulo_custom = input(f"  Título do erro [ENTER = {titulo_padrao}]: ").strip()
    if titulo_custom:
        titulo_padrao = titulo_custom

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

    return {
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


def _revalidar_pendentes_apos_hitl(
    modelo_novo: Any,
    kb: KnowledgeBase,
    xai_info: dict[str, Any],
    limiar_cv: float,
    pendentes_antes: list[dict[str, Any]],
) -> None:
    """Mostra o antes vs. depois nos mesmos registos que tinham sido guardados como desconhecidos."""
    _imprimir_titulo("FASE 4 — REVALIDAÇÃO PÓS-APRENDIZAGEM", "Como o sistema reage agora aos logs antes desconhecidos")
    # Porquê TemporaryDirectory: testa o novo modelo sem voltar a sujar `unknown_logs_queue.jsonl` nem o audit oficial
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)
        monitor_teste = LogMonitorAI(
            model=modelo_novo,
            knowledge_base=kb,
            xai_info=xai_info,
            limiar_decisao=limiar_cv,
            zona_incerteza=(ZONA_INCERTEZA_MIN, ZONA_INCERTEZA_MAX),
            unknown_logs_path=tmp_path / "verify_unknown.jsonl",
            audit_log_path=tmp_path / "verify_audit.jsonl",
        )
        for ev in pendentes_antes:
            res_depois = monitor_teste.processar_evento(ev)
            prob_antes = float(ev.get("prob_falha_ia", 0.0))
            print(
                f"  {ev['evento_id']} (Cod={ev['codigo_log']}, RAM={float(ev['utilizacao_ram']):.1f}%) | "
                f"Antes: {prob_antes:.1%} [ESCALADO] -> Agora: {res_depois['prob_falha']:.1%} [{res_depois['acao']}]"
            )


# ==============================================================================
# MOTOR PRINCIPAL DA DEMONSTRAÇÃO SOBRE `data/logs_servidor.csv`
# ==============================================================================
def executar_demo(
    auto: bool = False,
    do_zero: bool = False,
    limite: int = DEFAULT_LIMITE,
    inicio: int = 1,
    caminho_csv: Path = DATASET_PATH,
    velocidade: float | None = None,
) -> dict[str, Any]:
    """Executa leitura contínua do CSV, recolhe desconhecidos, aplica HITL no final e revalida."""
    _imprimir_titulo("ESTADO 0", f"Monitor Contínuo LogSentinel IA sobre {caminho_csv.name}")
    # O que faz: carrega o modelo campeão + estatísticas e repõe a KB para o estado inicial limpo
    modelo, summary = _carregar_ou_treinar_artefactos(do_zero=do_zero)
    kb = repor_estado_inicial()

    # De onde vem: `summary` vem de outputs/metrics/experiment_summary.json
    limiar_cv = float(summary["otimizacao_limiar_cv"]["melhor_limiar_f2"])  # Limiar ótimo 0.30 (F2-Score)
    xai_info = summary["xai"]                                                # Medianas e importâncias XAI
    best_rf_params = summary["melhores_hiperparametros"]["Random Forest"]    # Hiperparâmetros ótimos do GridSearch

    df_stream, total_csv = _carregar_logs_csv(caminho_csv=caminho_csv, inicio=inicio, limite=limite)

    # O que faz: cria o monitor e o gestor de ciclo HITL ligados aos mesmos caminhos de fila e KB
    monitor = LogMonitorAI(
        model=modelo,
        knowledge_base=kb,
        xai_info=xai_info,
        limiar_decisao=limiar_cv,
        zona_incerteza=(ZONA_INCERTEZA_MIN, ZONA_INCERTEZA_MAX),
        unknown_logs_path=UNKNOWN_LOGS_PATH,
        audit_log_path=AUDIT_LOG_PATH,
    )
    ciclo = CicloRetreinoHumano(
        knowledge_base=kb,
        unknown_logs_path=UNKNOWN_LOGS_PATH,
        human_resolved_path=HUMAN_RESOLVED_PATH,
    )

    print(f"Fonte real de logs    : {caminho_csv} ({total_csv} registos no ficheiro)")
    print(f"Janela a analisar     : a partir da linha {inicio} | limite={len(df_stream)} registo(s)")
    print(f"Modelo ativo          : Random Forest regularizada ({BEST_MODEL_PATH.name})")
    print(f"Limiar operacional CV : {limiar_cv:.2f} (otimizado para Recall/F2 em 5-Fold CV)")
    print(f"Códigos na KB inicial : {kb.listar_codigos()}")

    if not auto:
        input(f"\n[DEMO] Prima ENTER para iniciar a leitura contínua de {caminho_csv.name}...")

    _imprimir_titulo("FASE 1 — LEITURA DE LOGS", f"A processar {len(df_stream)} logs reais sem parar a recolha")

    # Contadores reais observados durante a leitura contínua do CSV
    stats: dict[str, Any] = {
        "lidos": 0,
        "normais": 0,
        "conhecidos": 0,
        "desconhecidos": 0,
        "aprendidos": [],
        "quality_gate": None,
    }
    atraso = velocidade if velocidade is not None else (0.0 if auto else 0.06)

    for pos, (_, row) in enumerate(df_stream.iterrows(), start=1):
        if atraso > 0:
            time.sleep(atraso)

        # Converte a linha real do CSV para dicionário (`LogMonitorAI` só lê FEATURE_COLUMNS)
        ev = row.to_dict()
        res = monitor.processar_evento(ev)
        stats["lidos"] += 1

        linha_csv = int(inicio + pos - 1)
        prefixo = (
            f"[Linha {linha_csv:04d}/{total_csv:04d}] {ev['evento_id']} | {ev['servidor_id']} | "
            f"Cod={res['codigo_log']} | RAM={ev['utilizacao_ram']:.1f}% CPU={ev['carga_cpu']:.1f}% "
            f"Warn={ev['freq_warnings_logs']} | Risco={res['prob_falha']:.1%}"
        )

        # RAMO 1 — Operação normal -> audita discretamente e continua
        if res["acao"] == "OPERACAO_NORMAL_MONITORIZADA":
            stats["normais"] += 1
            print(f"{prefixo} -> [NORMAL]")
            continue

        # RAMO 2 — Erro conhecido -> aplica XAI + envia solução ao utilizador e continua a ler o CSV
        if res["acao"] == "SOLUCAO_ENVIADA_UTILIZADOR_FINAL":
            stats["conhecidos"] += 1
            print(f"\n>>> {prefixo} -> [ERRO CONHECIDO -> SOLUÇÃO ENVIADA]")
            for linha in res["notificacao_utilizador_final"].splitlines():
                print(f"    {linha}")
            print("-" * 78)
            continue

        # RAMO 3 — Desconhecido / zona cinzenta -> NÃO inventa; guarda em fila para o admin rever no fim
        stats["desconhecidos"] += 1
        print(f"\n>>> {prefixo} -> [DESCONHECIDO -> GUARDADO PARA OS ENGENHEIROS]")
        print(f"    Utilizador final : {res['notificacao_utilizador_final']}")
        print(f"    Alerta engenharia: {res['notificacao_equipa_humana']}")
        print("-" * 78)

    # ==========================================================================
    # FASE 2 — No fim da leitura, mostra tudo o que ficou guardado como desconhecido
    # ==========================================================================
    pendentes = ciclo.ler_fila_pendentes()
    if not pendentes:
        _imprimir_titulo("FASE 2 — DESCONHECIDOS", "Nenhum erro/anomalia desconhecida encontrada")
        print(f"Todos os {stats['lidos']} logs lidos foram classificados como normais ou conhecidos.")
        print(f"Códigos na KB         : {kb.listar_codigos()}")
        print(f"Auditoria SHA-256     : {AUDIT_LOG_PATH}\n")
        return stats

    grupos = _agrupar_pendentes_por_codigo(pendentes)
    _apresentar_resumo_desconhecidos(grupos)

    # ==========================================================================
    # FASE 3 — Administradores / Engenheiros fornecem os dados para a IA aprender
    # ==========================================================================
    _imprimir_titulo("FASE 3 — INTERVENÇÃO HUMANA (HITL)", "Forneça diagnóstico e soluções para retreinar a IA")
    resolucoes_humanas: dict[str, dict[str, Any]] = {}
    for codigo, lista_eventos in grupos.items():
        dados_admin = _recolher_dados_admin_para_codigo(auto=auto, codigo=codigo, lista_eventos=lista_eventos)
        if dados_admin is not None:
            resolucoes_humanas[codigo] = dados_admin

    if not resolucoes_humanas:
        print("\n[HITL] Nenhuma resolução fornecida nesta sessão. Os logs permanecem guardados em fila.")
        return stats

    # Carrega o histórico base para juntar com os novos casos validados pelos engenheiros
    df_historico = pd.read_csv(DATASET_PATH, dtype={"codigo_log": str})
    rt = ciclo.executar_ciclo_retreino(
        df_historico=df_historico,
        resolucoes_humanas=resolucoes_humanas,
        best_rf_params=best_rf_params,
        seed=RANDOM_SEED,
    )
    monitor.atualizar_modelo(rt["modelo_retreinado"])
    stats["aprendidos"] = rt["codigos_aprendidos"]
    stats["quality_gate"] = rt["aprovado_quality_gate"]

    print("\n[RETREINO HITL CONCLUÍDO]")
    print(f"  Registos processados na fila  : {rt['n_logs_pendentes_processados']} (+{rt['n_registos_adicionados_treino']} exemplos no treino)")
    print(f"  Quality Gate aprovado         : {rt['aprovado_quality_gate']}")
    print(f"  Novos códigos catalogados KB  : {rt['codigos_aprendidos']}")
    print(f"  Recall 5-Fold CV (Antes->Dep.): {rt['recall_cv_antes']:.4f} -> {rt['recall_cv_depois']:.4f}")
    print(f"  F1 5-Fold CV (Antes->Depois)  : {rt['f1_cv_antes']:.4f} -> {rt['f1_cv_depois']:.4f}")
    print(f"  Cobertura OOF novos registos  : {rt['cobertura_novos_antes']:.0%} -> {rt['cobertura_novos_depois']:.0%}")
    print(f"  KB atualizada                 : {kb.listar_codigos()}")

    # FASE 4 — Revalidação imediata sobre os próprios eventos anteriormente desconhecidos
    _revalidar_pendentes_apos_hitl(
        modelo_novo=rt["modelo_retreinado"],
        kb=kb,
        xai_info=xai_info,
        limiar_cv=limiar_cv,
        pendentes_antes=pendentes,
    )

    _imprimir_titulo("RESUMO FINAL", "Ciclo completo concluído com sucesso")
    print(f"Logs reais lidos                 : {stats['lidos']}")
    print(f"Normais                          : {stats['normais']}")
    print(f"Erros conhecidos auto-resolvidos : {stats['conhecidos']}")
    print(f"Desconhecidos guardados no stream: {stats['desconhecidos']}")
    print(f"Códigos aprendidos via HITL      : {stats['aprendidos']} (Quality Gate: {stats['quality_gate']})")
    print(f"Base de Conhecimento final       : {kb.listar_codigos()}")
    print(f"Auditoria SHA-256                : {AUDIT_LOG_PATH}")
    print("\n[FIM DA DEMO] Para repor ao Estado 0 antes da próxima execução: python demo.py --reset\n")
    return stats


def main() -> None:
    # O que faz: configura os parâmetros aceites na linha de comandos para executar a demonstração
    parser = argparse.ArgumentParser(
        description="Demonstração real sobre data/logs_servidor.csv: guarda desconhecidos e aprende no final (HITL)."
    )
    parser.add_argument("--auto", action="store_true", help="Executa tudo automaticamente sem pausas interativas.")
    parser.add_argument(
        "--limite", "--csv", dest="limite", type=int, default=DEFAULT_LIMITE, metavar="N",
        help=f"Número de logs reais a ler do CSV (padrão: {DEFAULT_LIMITE}; 0 = ler todo o ficheiro).",
    )
    parser.add_argument("--inicio", type=int, default=1, metavar="K", help="Linha inicial do CSV (1-indexada; padrão: 1).")
    parser.add_argument(
        "--ficheiro", type=Path, default=DATASET_PATH,
        help="Caminho alternativo de CSV com a mesma estrutura (padrão: data/logs_servidor.csv).",
    )
    parser.add_argument(
        "--velocidade", type=float, default=None, metavar="SEG",
        help="Pausa em segundos por linha lida no modo interativo (padrão: 0.06s).",
    )
    parser.add_argument("--do-zero", action="store_true", help="Re-executa o treino completo (src.main) antes da demo.")
    parser.add_argument("--reset", action="store_true", help="Repõe apenas a KB e filas pendentes ao Estado 0 e termina.")
    args = parser.parse_args()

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
        velocidade=args.velocidade,
    )


if __name__ == "__main__":
    main()
