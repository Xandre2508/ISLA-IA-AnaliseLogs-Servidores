"""Gestão da Base de Conhecimento (Knowledge Base) de erros conhecidos e soluções.

Mantém um catálogo persistente em JSON que mapeia códigos de erro de servidor
já aprendidos para a respetiva causa raiz, severidade e instruções claras de
resolução a apresentar diretamente ao utilizador final. Permite ainda registar
novas soluções encontradas pela equipa humana após análise de logs desconhecidos.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from config.settings import KNOWLEDGE_BASE_PATH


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
    """Interface de leitura e atualização incremental da Base de Conhecimento."""
    # PORQUÊ separar KB do modelo ML: A Random Forest diz "há risco de falha (0-100%)";
    # esta KB diz "qual é o procedimento humano validado em 3 passos para esse código".

    def __init__(self, path: Path = KNOWLEDGE_BASE_PATH) -> None:
        self.path = Path(path)
        self._data: dict[str, dict[str, Any]] = {}
        self.carregar_ou_inicializar()

    def carregar_ou_inicializar(self) -> None:
        """Carrega a base existente ou inicializa com os erros conhecidos base."""
        if self.path.exists():
            with self.path.open("r", encoding="utf-8") as f:
                self._data = json.load(f)
        else:
            self._data = {k: dict(v) for k, v in INITIAL_KNOWLEDGE_BASE.items()}
            self.guardar()

    def guardar(self) -> None:
        """Persiste o estado atual da Base de Conhecimento em disco."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("w", encoding="utf-8") as f:
            json.dump(self._data, f, ensure_ascii=False, indent=2)

    def reset_inicial(self) -> None:
        """Repõe a Base de Conhecimento para o estado inicial (útil em demonstrações e testes)."""
        self._data = {k: dict(v) for k, v in INITIAL_KNOWLEDGE_BASE.items()}
        self.guardar()

    def erro_conhecido(self, codigo_log: str) -> bool:
        """Indica se o código de log já possui solução adquirida e validada."""
        return str(codigo_log) in self._data

    def obter_solucao(self, codigo_log: str) -> dict[str, Any] | None:
        """Devolve os detalhes da solução conhecida para o código de log, ou None."""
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
        """Incorpora na Base de Conhecimento uma nova solução descoberta por humanos."""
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
        """Lista todos os códigos de erro atualmente conhecidos pela IA."""
        return sorted(self._data.keys())
