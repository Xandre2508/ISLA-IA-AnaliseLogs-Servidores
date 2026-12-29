"""Gestão da Base de Conhecimento (Knowledge Base) de erros conhecidos e soluções."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# De onde vem: `KNOWLEDGE_BASE_PATH` (`data/knowledge_base.json`) vem de `config/settings.py`
from config.settings import KNOWLEDGE_BASE_PATH

# O que faz: Catálogo inicial de 3 erros já conhecidos antes da equipa humana ensinar códigos novos
# Porquê: A IA só prevê risco [0..1]; a solução segura enviada ao utilizador vem sempre deste catálogo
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
    """Lê, consulta e grava soluções de erro em `knowledge_base.json`."""

    def __init__(self, path: Path = KNOWLEDGE_BASE_PATH) -> None:
        # `self.path`: onde o JSON é guardado (padrão em `data/knowledge_base.json`, ou pasta temp nos testes)
        self.path = Path(path)
        # `self._data`: dicionário em memória no formato {codigo_log: {titulo, causa_raiz, passos_solucao, ...}}
        self._data: dict[str, dict[str, Any]] = {}
        self.carregar_ou_inicializar()

    def carregar_ou_inicializar(self) -> None:
        """Se o ficheiro JSON existir carrega-o; caso contrário cria um novo com os 3 códigos base."""
        if self.path.exists():
            with self.path.open("r", encoding="utf-8") as f:
                self._data = json.load(f)
        else:
            self._data = {k: dict(v) for k, v in INITIAL_KNOWLEDGE_BASE.items()}
            self.guardar()

    def guardar(self) -> None:
        """Persiste o conteúdo de `self._data` para o ficheiro JSON em disco."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("w", encoding="utf-8") as f:
            json.dump(self._data, f, ensure_ascii=False, indent=2)

    def reset_inicial(self) -> None:
        """Repõe a KB para apenas `{204, 307, 409}`, apagando erros aprendidos anteriormente."""
        # Porquê: Garante que cada execução reprodutível do `main.py` ou testes começa do mesmo ponto
        self._data = {k: dict(v) for k, v in INITIAL_KNOWLEDGE_BASE.items()}
        self.guardar()

    def erro_conhecido(self, codigo_log: str) -> bool:
        """Verifica se o `codigo_log` já existe no catálogo (`True` = tem solução validada)."""
        return str(codigo_log) in self._data

    def obter_solucao(self, codigo_log: str) -> dict[str, Any] | None:
        """Devolve o registo completo do erro (`titulo`, `causa_raiz`, `passos_solucao`) ou None."""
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
        """Adiciona uma nova solução validada pela equipa humana e grava logo em disco."""
        # De onde vem: Chamado em `src/human_retraining.py` quando um erro inédito (ex.: 512) é resolvido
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
            "origem": "analise_humana_hitl",  # Regista que foi aprendido via Human-in-the-Loop
            "data_aprendizagem": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        }
        self._data[codigo] = entrada
        self.guardar()
        return entrada

    def listar_codigos(self) -> list[str]:
        """Devolve a lista ordenada dos códigos atualmente catalogados na KB."""
        return sorted(self._data.keys())
