"""Motor contínuo de análise de logs de servidor (LogMonitorAI)."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.pipeline import Pipeline

# DE ONDE VÊM:
# - Caminhos e limiares padrão vêm de `config/settings.py`
# - `explicar_evento_local` vem de `src/evaluation.py` (gera fatores XAI por evento)
# - `KnowledgeBase` vem de `src/knowledge_base.py` (guarda soluções conhecidas)
from config.settings import (
    AUDIT_LOG_PATH,
    FEATURE_COLUMNS,
    LIMIAR_DECISAO,
    UNKNOWN_LOGS_PATH,
    ZONA_INCERTEZA_MAX,
    ZONA_INCERTEZA_MIN,
)
from src.evaluation import explicar_evento_local
from src.knowledge_base import KnowledgeBase


def _hash_evento(evento: dict[str, Any]) -> str:
    """Cria hash SHA-256 determinístico do evento para auditoria e prova de integridade."""
    canonical = json.dumps(evento, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _escrever_jsonl(caminho: Path, registo: dict[str, Any]) -> None:
    """Adiciona uma linha JSON ao ficheiro `.jsonl` indicado (helper partilhado)."""
    caminho.parent.mkdir(parents=True, exist_ok=True)
    with caminho.open("a", encoding="utf-8") as f:
        f.write(json.dumps(registo, ensure_ascii=False) + "\n")


class LogMonitorAI:
    """Agente contínuo que classifica logs em tempo real e decide entre 3 ações."""

    def __init__(
        self,
        model: Pipeline,
        knowledge_base: KnowledgeBase,
        xai_info: dict[str, Any],
        limiar_decisao: float = LIMIAR_DECISAO,
        zona_incerteza: tuple[float, float] = (ZONA_INCERTEZA_MIN, ZONA_INCERTEZA_MAX),
        unknown_logs_path: Path = UNKNOWN_LOGS_PATH,
        audit_log_path: Path = AUDIT_LOG_PATH,
    ) -> None:
        # DE ONDE VÊM:
        # - `model`: Pipeline Random Forest treinado em `src/modeling.py`
        # - `knowledge_base`: Instância de `KnowledgeBase` (`data/knowledge_base.json`)
        # - `xai_info`: Importância global calculada por `calcular_xai()` em `src/evaluation.py`
        # - `limiar_decisao`: Corte operacional (0.30 afinado em CV pelo F2-Score)
        self.model = model
        self.kb = knowledge_base
        self.xai_info = xai_info
        self.limiar_decisao = limiar_decisao
        self.incerteza_min, self.incerteza_max = zona_incerteza
        self.unknown_logs_path = Path(unknown_logs_path)
        self.audit_log_path = Path(audit_log_path)

    def atualizar_modelo(self, novo_modelo: Pipeline) -> None:
        """Substitui o modelo ativo em memória após retreinamento aprovado no Quality Gate."""
        self.model = novo_modelo

    def limpar_fila_desconhecidos(self) -> None:
        """Remove a fila de logs desconhecidos antes de iniciar uma execução limpa."""
        if self.unknown_logs_path.exists():
            self.unknown_logs_path.unlink()

    def processar_evento(self, evento: dict[str, Any]) -> dict[str, Any]:
        """Analisa um log recebido no servidor e escolhe 1 de 3 vias operacionais.

        DE ONDE VEM: `evento` chega do stream de produção (`gerar_stream_producao()` ou demo).
        PORQUÊ: Separa eventos de rotina, erros já conhecidos (XAI + solução) e erros inéditos (HITL).
        """
        # 1. Prepara linha com as 6 variáveis de entrada (`FEATURE_COLUMNS`) para o Pipeline
        df_evento = pd.DataFrame([{col: evento[col] for col in FEATURE_COLUMNS}])
        df_evento["codigo_log"] = df_evento["codigo_log"].astype(str)

        # 2. IA calcula probabilidade de falha [0.0 a 1.0], verifica a KB e gera razões XAI locais
        prob_falha = float(self.model.predict_proba(df_evento)[0, 1])
        codigo = str(evento["codigo_log"])
        conhecido_kb = self.kb.erro_conhecido(codigo)
        explicacao_xai = explicar_evento_local(evento, self.xai_info, model=self.model)
        destinatario = str(evento.get("utilizador_final", "utilizador@empresa.pt"))

        na_zona_incerta = self.incerteza_min <= prob_falha < self.incerteza_max
        erro_novo_suspeito = not conhecido_kb and (codigo != "100" or prob_falha >= self.incerteza_min)
        conhecido_incerto = conhecido_kb and na_zona_incerta and prob_falha < self.limiar_decisao

        # RAMO 1: Código desconhecido ou previsão incerta -> NÃO inventa resposta! Guarda log e alerta equipa
        if erro_novo_suspeito or conhecido_incerto:
            acao = "ESCALADO_HUMANO_LOG_GUARDADO"
            motivo = (
                f"Código '{codigo}' sem solução adquirida na Base de Conhecimento."
                if not conhecido_kb
                else f"Probabilidade na zona cinzenta ({prob_falha:.1%}) — requer validação humana."
            )
            _escrever_jsonl(
                self.unknown_logs_path,
                {
                    "evento_id": evento.get("evento_id"),
                    "timestamp": evento.get("timestamp")
                    or datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
                    "servidor_id": evento.get("servidor_id"),
                    "utilizador_final": destinatario,
                    "hora_atualizacao": int(evento["hora_atualizacao"]),
                    "dia_semana": int(evento["dia_semana"]),
                    "utilizacao_ram": float(evento["utilizacao_ram"]),
                    "carga_cpu": float(evento["carga_cpu"]),
                    "freq_warnings_logs": int(evento["freq_warnings_logs"]),
                    "codigo_log": codigo,
                    "mensagem_log": evento.get("mensagem_log", ""),
                    "prob_falha_ia": round(prob_falha, 4),
                    "explicacao_xai": explicacao_xai,
                    "motivo_escalamento": motivo,
                    "sha256_payload": _hash_evento(evento),
                    "estado_revisao": "PENDENTE_ANALISE_HUMANA",
                },
            )
            resposta: dict[str, Any] = {
                "evento_id": evento.get("evento_id"),
                "codigo_log": codigo,
                "prob_falha": round(prob_falha, 4),
                "acao": acao,
                "notificacao_utilizador_final": (
                    f"[LogSentinel IA -> {destinatario}] Detetámos uma anomalia não catalogada "
                    f"(Código {codigo}) no servidor {evento.get('servidor_id')}. "
                    "O log foi guardado e encaminhado para a nossa equipa técnica analisar a solução."
                ),
                "notificacao_equipa_humana": (
                    f"[ALERTA ENGENHARIA] Evento {evento.get('evento_id')} ({motivo}) "
                    f"guardado em {self.unknown_logs_path.name}. Fatores XAI: {'; '.join(explicacao_xai)}."
                ),
                "explicacao_xai": explicacao_xai,
            }

        # RAMO 2: Erro está na KB e probabilidade >= limiar -> envia solução XAI ao utilizador final
        elif conhecido_kb and prob_falha >= self.limiar_decisao:
            acao = "SOLUCAO_ENVIADA_UTILIZADOR_FINAL"
            sol = self.kb.obter_solucao(codigo)
            assert sol is not None
            passos_fmt = "\n".join(sol["passos_solucao"])
            resposta = {
                "evento_id": evento.get("evento_id"),
                "codigo_log": codigo,
                "prob_falha": round(prob_falha, 4),
                "acao": acao,
                "titulo_erro": sol["titulo"],
                "notificacao_utilizador_final": (
                    f"[LogSentinel IA -> {destinatario}] {sol['mensagem_utilizador_final']}\n"
                    f"Diagnóstico ({sol['titulo']} | Confiança IA: {prob_falha:.1%}):\n"
                    f"- Fatores detetados: {'; '.join(explicacao_xai)}\n"
                    f"Solução recomendada:\n{passos_fmt}"
                ),
                "notificacao_equipa_humana": None,
                "explicacao_xai": explicacao_xai,
            }

        # RAMO 3: Operação Normal -> regista apenas auditoria (sem incomodar o utilizador)
        else:
            acao = "OPERACAO_NORMAL_MONITORIZADA"
            resposta = {
                "evento_id": evento.get("evento_id"),
                "codigo_log": codigo,
                "prob_falha": round(prob_falha, 4),
                "acao": acao,
                "notificacao_utilizador_final": None,
                "notificacao_equipa_humana": None,
                "explicacao_xai": explicacao_xai,
            }

        # Regista sempre a decisão em `monitor_audit.jsonl` (conformidade EU AI Act Art. 12.º)
        _escrever_jsonl(
            self.audit_log_path,
            {
                "evento_id": resposta["evento_id"],
                "codigo_log": codigo,
                "prob_falha": resposta["prob_falha"],
                "acao": acao,
                "timestamp_decisao": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
            },
        )
        return resposta

    def executar_monitorizacao_continua(self, stream_eventos: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Processa sequencialmente uma lista de eventos de servidor (`stream_eventos`)."""
        return [self.processar_evento(ev) for ev in stream_eventos]
