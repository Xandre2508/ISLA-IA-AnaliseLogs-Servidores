"""Gestão da Base de Conhecimento (Knowledge Base) de erros conhecidos e soluções."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# DE ONDE VEM: `KNOWLEDGE_BASE_PATH` (`data/knowledge_base.json`) vem de `config/settings.py`
from config.settings import KNOWLEDGE_BASE_PATH

# O QUE FAZ: Catálogo base de 3 erros conhecidos no arranque antes de aprender erros novos via HITL
# PORQUÊ: A IA prevê risco, mas as instruções seguras vêm apenas de soluções validadas nesta KB
INITIAL_KNOWLEDGE_BASE: dict[str, dict[str, Any]] = {
    "204": {
        "codigo_log": "204",
        "titulo": "Fuga de Memória no Agente de Atualização (Memory Leak)",
        "severidade": "ALTA",
        "causa_raiz": "Acumulação progressiva de objetos em cache não libertados pelo patch-agent após atualização.",
        "mensagem_utilizador_final": (
            "Detetámos um consumo excessivo de memória associado ao erro conhecido 204. "
            "Para resolver de imediato e evitar a paragem da sua estação de trabalho, siga os passos abaixo."
        ),
        "passos_solucao": [
            "1. Guardar os ficheiros abertos para evitar perda de trabalho.",
            "2. Executar a limpeza da cache temporária do agente de atualização (`sudo systemctl restart patch-agent` ou script de manutenção rápida).",
            "3. Caso a utilização de RAM permaneça acima de 85% após 2 minutos, ativar o rollback automático da última atualização.",
        ],
        "origem": "historico_inicial",
        "data_aprendizagem": "2026-11-11T10:00:00Z",
    },
    "307": {
        "codigo_log": "307",
        "titulo": "Timeout de Ligação ao Pool de Base de Dados / Gateway",
        "severidade": "MEDIA-ALTA",
        "causa_raiz": "Esgotamento do pool de ligações TCP/SQL ou resolução DNS intermitente após reinício de serviço.",
        "mensagem_utilizador_final": (
            "O seu sistema está a ser afetado por um erro conhecido de ligação (Código 307 - Timeout de Rede/BD). "
            "Aplique os procedimentos indicados para restabelecer o serviço de forma segura."
        ),
        "passos_solucao": [
            "1. Verificar se a ligação VPN corporativa e a rede interna estão ativas.",
            "2. Renovar a cache DNS e reiniciar a sessão da aplicação cliente.",
            "3. Aguardar 30 segundos pelo reestabelecimento automático do pool; não submeter pedidos duplicados durante esse intervalo.",
        ],
        "origem": "historico_inicial",
        "data_aprendizagem": "2026-11-11T10:00:00Z",
    },
    "409": {
        "codigo_log": "409",
        "titulo": "Conflito de Bloqueio (Deadlock) entre Processos de Sincronização",
        "severidade": "ALTA",
        "causa_raiz": "Duas instâncias concorrentes do serviço de sincronização tentaram escrever em simultâneo no mesmo ficheiro de estado.",
        "mensagem_utilizador_final": (
            "Identificámos um conflito conhecido entre processos de sincronização (Código 409 - Deadlock). "
            "Siga as instruções abaixo para desbloquear a sua aplicação."
        ),
        "passos_solucao": [
            "1. Fechar as janelas pendentes do sincronizador local para libertar o ficheiro de lock.",
            "2. Aguardar 15 segundos e executar 'Sincronizar Novamente' no painel de utilizador.",
            "3. Confirmar no indicador de estado que a fila de sincronização voltou a verde.",
        ],
        "origem": "historico_inicial",
        "data_aprendizagem": "2026-11-11T10:00:00Z",
    },
}


class KnowledgeBase:
    """Lê, consulta e grava soluções de erro em `knowledge_base.json`.

    PORQUÊ separar KB do modelo ML: A Random Forest diz "há risco de falha (0-100%)";
    esta classe guarda os passos validados por engenheiros para cada código conhecido.
    """

    def __init__(self, path: Path = KNOWLEDGE_BASE_PATH) -> None:
        self.path = Path(path)
        self._data: dict[str, dict[str, Any]] = {}
        self.carregar_ou_inicializar()

    def carregar_ou_inicializar(self) -> None:
        """Carrega o JSON existente ou cria um novo com os 3 erros iniciais (`204`, `307`, `409`)."""
        if self.path.exists():
            with self.path.open("r", encoding="utf-8") as f:
                self._data = json.load(f)
        else:
            self._data = {k: dict(v) for k, v in INITIAL_KNOWLEDGE_BASE.items()}
            self.guardar()

    def guardar(self) -> None:
        """Grava o dicionário `_data` no ficheiro `knowledge_base.json`."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("w", encoding="utf-8") as f:
            json.dump(self._data, f, ensure_ascii=False, indent=2)

    def reset_inicial(self) -> None:
        """Repõe a KB para apenas os 3 erros base (limpa códigos aprendidos em execuções anteriores)."""
        self._data = {k: dict(v) for k, v in INITIAL_KNOWLEDGE_BASE.items()}
        self.guardar()

    def erro_conhecido(self, codigo_log: str) -> bool:
        """Devolve True se o `codigo_log` já tiver solução registada na KB."""
        return str(codigo_log) in self._data

    def obter_solucao(self, codigo_log: str) -> dict[str, Any] | None:
        """Devolve o dicionário da solução (`titulo`, `causa_raiz`, `passos_solucao`) ou None."""
        return self._data.get(str(codigo_log))

    def registar_solucao_humana(
        self,
        codigo_log: str,
        titulo: str,
        severidade: str,
        causa_raiz: str,
        mensagem_utilizador_final: str,
        passos_solucao: list[str],
    ) -> dict[str, Any]:
        """Adiciona à KB uma nova solução escrita pela equipa humana (origem `analise_humana_hitl`).

        DE ONDE VEM: Chamado por `CicloRetreinoHumano` (`src/human_retraining.py`) após resolver logs desconhecidos.
        """
        codigo = str(codigo_log).strip()
        if not codigo:
            raise ValueError("O código de log não pode estar vazio.")
        if not passos_solucao:
            raise ValueError("Devem ser fornecidos passos de solução válidos.")

        entrada = {
            "codigo_log": codigo,
            "titulo": titulo,
            "severidade": severidade,
            "causa_raiz": causa_raiz,
            "mensagem_utilizador_final": mensagem_utilizador_final,
            "passos_solucao": list(passos_solucao),
            "origem": "analise_humana_hitl",
            "data_aprendizagem": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        }
        self._data[codigo] = entrada
        self.guardar()
        return entrada

    def listar_codigos(self) -> list[str]:
        """Lista ordenada dos códigos de erro atualmente conhecidos na KB."""
        return sorted(self._data.keys())
