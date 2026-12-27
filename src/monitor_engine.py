"""Motor contínuo de análise de logs de servidor (LogMonitorAI).

Simula e executa a monitorização contínua no servidor:
- Se ocorrer um erro conhecido e o modelo tiver confiança suficiente:
  entra diretamente em contacto com o utilizador final e apresenta a solução adquirida.
- Se ocorrer um erro desconhecido (código não catalogado na Base de Conhecimento)
  ou uma previsão incerta na zona cinzenta: guarda integralmente os logs para
  análise humana e envia alerta à equipa de engenharia para posterior retreinamento.
- Se o evento for normal: regista apenas telemetria de auditoria (sem incomodar o utilizador).
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.pipeline import Pipeline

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
    """Gera hash SHA-256 determinístico do payload de log para auditoria e integridade."""
    canonical = json.dumps(evento, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class LogMonitorAI:
    """Agente de IA contínuo para análise de logs e triagem inteligente."""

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
        self.model = model
        self.kb = knowledge_base
        self.xai_info = xai_info
        self.limiar_decisao = limiar_decisao
        self.incerteza_min, self.incerteza_max = zona_incerteza
        self.unknown_logs_path = Path(unknown_logs_path)
        self.audit_log_path = Path(audit_log_path)

    def atualizar_modelo(self, novo_modelo: Pipeline) -> None:
        """Promove um modelo retreinado para produção sem reiniciar o serviço."""
        self.model = novo_modelo

    def limpar_fila_desconhecidos(self) -> None:
        """Limpa a fila de logs desconhecidos (útil antes de uma nova execução limpa)."""
        if self.unknown_logs_path.exists():
            self.unknown_logs_path.unlink()

    def _guardar_log_desconhecido(self, registo: dict[str, Any]) -> None:
        self.unknown_logs_path.parent.mkdir(parents=True, exist_ok=True)
        with self.unknown_logs_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(registo, ensure_ascii=False) + "\n")

    def _registar_auditoria(self, registo: dict[str, Any]) -> None:
        self.audit_log_path.parent.mkdir(parents=True, exist_ok=True)
        with self.audit_log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(registo, ensure_ascii=False) + "\n")

    def processar_evento(self, evento: dict[str, Any]) -> dict[str, Any]:
        """Analisa um evento individual de log/telemetria e decide a ação operacional."""
        df_evento = pd.DataFrame(
            [{col: evento[col] for col in FEATURE_COLUMNS}]
        )
        df_evento["codigo_log"] = df_evento["codigo_log"].astype(str)

        # 1) Pede à IA a probabilidade de falha [0.0 a 1.0], 2) vê se o código existe na KB, 3) gera razões XAI
        prob_falha = float(self.model.predict_proba(df_evento)[0, 1])
        codigo = str(evento["codigo_log"])
        conhecido_kb = self.kb.erro_conhecido(codigo)
        explicacao_xai = explicar_evento_local(evento, self.xai_info, model=self.model)
        destinatario = str(evento.get("utilizador_final", "utilizador@empresa.pt"))

        na_zona_incerta = self.incerteza_min <= prob_falha < self.incerteza_max
        indica_erro_nao_rotina = codigo != "100"

        # Ramo 1: Padrão Desconhecido (código não está na KB e há suspeita/erro, ou zona incerta)
        # PORQUÊ (EU AI Act Art. 14 - Supervisão Humana): O agente NUNCA inventa passos para códigos inéditos;
        # preserva o evento com SHA-256 em unknown_logs_queue.jsonl e alerta a equipa técnica
        if (not conhecido_kb and (indica_erro_nao_rotina or prob_falha >= self.incerteza_min)) or (
            conhecido_kb and na_zona_incerta and prob_falha < self.limiar_decisao
        ):
            acao = "ESCALADO_HUMANO_LOG_GUARDADO"
            motivo_escalamento = (
                f"Código '{codigo}' sem solução adquirida na Base de Conhecimento."
                if not conhecido_kb
                else f"Probabilidade na zona cinzenta ({prob_falha:.1%}) — requer validação humana."
            )
            registo_desconhecido = {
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
                "motivo_escalamento": motivo_escalamento,
                "sha256_payload": _hash_evento(evento),
                "estado_revisao": "PENDENTE_ANALISE_HUMANA",
            }
            self._guardar_log_desconhecido(registo_desconhecido)

            resposta = {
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
                    f"[ALERTA ENGENHARIA] Evento {evento.get('evento_id')} ({motivo_escalamento}) "
                    f"guardado em {self.unknown_logs_path.name}. Fatores XAI: {'; '.join(explicacao_xai)}."
                ),
                "explicacao_xai": explicacao_xai,
            }

        # Ramo 2: Erro Conhecido detetado com confiança -> Contacto imediato ao Utilizador Final
        # O QUE FAZ: Junta a previsão da IA (prob_falha + XAI) com o procedimento validado da Base de Conhecimento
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

        # Ramo 3: Operação Normal (código 100 e probabilidade abaixo do limiar)
        # PORQUÊ: Evita fadiga de alertas — eventos normais não incomodam o utilizador, ficam só auditados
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

        self._registar_auditoria(
            {
                "evento_id": resposta["evento_id"],
                "codigo_log": codigo,
                "prob_falha": resposta["prob_falha"],
                "acao": acao,
                "timestamp_decisao": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
            }
        )
        return resposta

    def executar_monitorizacao_continua(
        self, stream_eventos: list[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        """Processa sequencialmente um fluxo contínuo de logs de servidor."""
        return [self.processar_evento(ev) for ev in stream_eventos]
