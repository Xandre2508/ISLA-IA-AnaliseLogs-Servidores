"""Gerador reprodutível do dataset histórico de logs de servidor e eventos de produção."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

# DE ONDE VEM: config/settings.py define o caminho padrão do CSV e a semente (42)
# PORQUÊ: Centralizar caminhos e semente garante reprodutibilidade em qualquer PC
from config.settings import DATASET_PATH, DATA_DIR, RANDOM_SEED

# O QUE FAZ: Associa cada código de erro a uma mensagem típica de log de servidor
LOG_MESSAGES_BY_CODE: dict[str, str] = {
    "100": "INFO [srv-agent] Verificação periódica concluída; serviços operacionais.",
    "204": "ERROR [patch-agent] Crescimento anómalo de heap / Memory Leak detetado.",
    "307": "ERROR [net-gateway] Timeout na ligação ao pool de base de dados e DNS.",
    "409": "ERROR [sync-worker] Conflito de bloqueio (Deadlock) entre threads de escrita.",
    "999": "WARN [kernel-mon] Assinatura anómala não catalogada no fluxo de telemetria.",
}

# Tabela de perfis estatísticos por código: (média_RAM, dp_RAM, média_CPU, dp_CPU, média_warnings)
# PORQUÊ: Substitui vários if/elif repetidos e mantém exatamente a mesma simulação realista
_PERFIS_TELEMETRIA: dict[str, tuple[float, float, float, float, float]] = {
    "100": (56.0, 17.5, 46.0, 18.0, 3.6),   # Rotina normal
    "204": (78.5, 11.5, 62.0, 15.0, 9.5),   # Memory leak puxa RAM para cima
    "307": (66.0, 14.0, 70.0, 16.0, 9.8),   # Timeout rede/BD puxa CPU e warnings
    "409": (72.0, 13.5, 76.0, 14.0, 8.8),   # Deadlock exige CPU elevada
}
_PERFIL_RARO_DEFAULT = (74.0, 14.5, 73.0, 15.0, 10.5)  # Perfil para o código 999


def gerar_dataset_historico(
    n_amostras: int = 1500,
    seed: int = RANDOM_SEED,
    output_path: Path = DATASET_PATH,
) -> pd.DataFrame:
    """Gera e guarda em CSV o dataset histórico rotulado (`logs_servidor.csv`).

    DE ONDE VEM:
    - `n_amostras` (1500) e `output_path` vêm de `src/main.py` (usando `DATASET_PATH` de `config/settings.py`).
    - `seed` vem de `RANDOM_SEED = 42` em `config/settings.py`.
    """
    # O QUE FAZ: Inicializa o gerador pseudoaleatório com semente fixa
    # PORQUÊ: Assim gera sempre os mesmos 1500 logs e o mesmo SHA-256 em qualquer execução
    rng = np.random.default_rng(seed)

    # O QUE FAZ: Sortea a hora (0-23h) com maior peso no horário laboral e janela noturna (00-03h)
    horas_possiveis = np.arange(24)
    pesos_hora = np.array(
        [
            0.055, 0.055, 0.065, 0.060, 0.035, 0.025,
            0.020, 0.030, 0.045, 0.055, 0.055, 0.050,
            0.040, 0.045, 0.050, 0.050, 0.045, 0.040,
            0.035, 0.030, 0.030, 0.035, 0.045, 0.060,
        ]
    )
    pesos_hora = pesos_hora / pesos_hora.sum()
    hora_atualizacao = rng.choice(horas_possiveis, size=n_amostras, p=pesos_hora)
    dia_semana = rng.integers(0, 7, size=n_amostras)

    # O QUE FAZ: Sortea o código do evento (maioria 100 rotina = 62%, restantes erros/anomalias)
    # PORQUÊ: Simula o desbalanceamento natural dos servidores reais (~21.7% de falhas)
    codigos_lista = np.array(["100", "204", "307", "409", "999"])
    pesos_codigos = np.array([0.62, 0.14, 0.11, 0.09, 0.04])
    codigo_log = rng.choice(codigos_lista, size=n_amostras, p=pesos_codigos)

    # Vetores vazios que vão guardar as 3 métricas técnicas geradas linha a linha
    utilizacao_ram = np.zeros(n_amostras, dtype=float)
    carga_cpu = np.zeros(n_amostras, dtype=float)
    freq_warnings = np.zeros(n_amostras, dtype=int)

    for idx, cod in enumerate(codigo_log):
        ram_m, ram_sd, cpu_m, cpu_sd, warn_lam = _PERFIS_TELEMETRIA.get(cod, _PERFIL_RARO_DEFAULT)
        utilizacao_ram[idx] = rng.normal(ram_m, ram_sd)
        carga_cpu[idx] = rng.normal(cpu_m, cpu_sd)
        freq_warnings[idx] = rng.poisson(warn_lam)

    # Limita aos intervalos físicos realistas (RAM 20-99.5%, CPU 10-99.5%, warnings 0-28)
    utilizacao_ram = np.clip(np.round(utilizacao_ram, 1), 20.0, 99.5)
    carga_cpu = np.clip(np.round(carga_cpu, 1), 10.0, 99.5)
    freq_warnings = np.clip(freq_warnings, 0, 28)

    # O QUE FAZ: Calcula fatores binários de risco combinado (efeitos não-lineares reais)
    # PORQUÊ: Obriga a IA a aprender interações (ex.: RAM alta + muitos warnings) em vez de regras simples lineares
    fora_horas = ((hora_atualizacao <= 5) | (hora_atualizacao >= 22)).astype(float)
    fim_semana = (dia_semana >= 5).astype(float)
    sobrecarga_conjunta = ((utilizacao_ram > 75.0) & (carga_cpu > 68.0)).astype(float)
    cascata_warnings = ((utilizacao_ram > 70.0) & (freq_warnings >= 8)).astype(float)
    saturacao_noturna = ((fora_horas > 0) & (utilizacao_ram > 72.0) & (freq_warnings >= 5)).astype(float)
    saturacao_extrema = ((utilizacao_ram > 88.0) & (freq_warnings >= 6)).astype(float)

    efeito_codigo = np.where(codigo_log == "100", -0.55, np.where(codigo_log == "999", 1.10, 0.95))

    # O QUE FAZ: Soma efeitos lineares + não-lineares + ruído aleatório para calcular probabilidade logística
    # PORQUÊ: Ruído garante que o dataset não é 100% separável artificialmente (evita métricas irreais de 100%)
    logit = (
        -3.55
        + 0.015 * (utilizacao_ram - 65.0)
        + 0.010 * (carga_cpu - 60.0)
        + 0.09 * (freq_warnings - 6.0)
        + 0.30 * fora_horas
        + 0.20 * fim_semana
        + 3.10 * sobrecarga_conjunta
        + 2.95 * cascata_warnings
        + 2.65 * saturacao_noturna
        + 2.20 * saturacao_extrema
        + efeito_codigo
        + rng.normal(0.0, 0.22, size=n_amostras)
    )
    prob_falha = 1.0 / (1.0 + np.exp(-logit))
    # Variável alvo final (0 = Normal, 1 = Falha) decidida por probabilidade
    estado_servidor = (rng.random(n_amostras) < prob_falha).astype(int)

    # Metadados operacionais (não entram no treino do modelo para cumprir RGPD)
    servidores = [f"srv-gaia-{i:02d}" for i in range(1, 9)]
    utilizadores = [
        "ana.silva@empresa.pt",
        "bruno.costa@empresa.pt",
        "carla.mendes@empresa.pt",
        "diogo.ferreira@empresa.pt",
        "ines.martins@empresa.pt",
    ]
    timestamps = pd.date_range("2026-09-01 00:00:00", periods=n_amostras, freq="47min")

    df = pd.DataFrame(
        {
            "evento_id": [f"EVT-2026-{i + 1:04d}" for i in range(n_amostras)],
            "timestamp": timestamps.astype(str),
            "servidor_id": rng.choice(servidores, size=n_amostras),
            "utilizador_final": rng.choice(utilizadores, size=n_amostras),
            "hora_atualizacao": hora_atualizacao.astype(int),
            "dia_semana": dia_semana.astype(int),
            "utilizacao_ram": utilizacao_ram,
            "carga_cpu": carga_cpu,
            "freq_warnings_logs": freq_warnings.astype(int),
            "codigo_log": codigo_log.astype(str),
            "mensagem_log": [LOG_MESSAGES_BY_CODE[c] for c in codigo_log],
            "estado_servidor": estado_servidor,
        }
    )

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    return df


def gerar_stream_producao() -> list[dict[str, Any]]:
    """Devolve 6 eventos simulados de produção para testar o motor contínuo (LogMonitorAI).

    DE ONDE VEM: Usado por `src/main.py` e `tests/test_pipeline.py`.
    PORQUÊ: Testa os 3 fluxos reais: rotina (100), conhecidos (204, 307) e inéditos (512, 618, 999).
    """
    return [
        {
            "evento_id": "LIVE-2026-101",
            "timestamp": "2026-11-29T09:15:00",
            "servidor_id": "srv-gaia-01",
            "utilizador_final": "ana.silva@empresa.pt",
            "hora_atualizacao": 10,
            "dia_semana": 1,
            "utilizacao_ram": 48.5,
            "carga_cpu": 34.2,
            "freq_warnings_logs": 1,
            "codigo_log": "100",
            "mensagem_log": "INFO [srv-agent] Monitorização horária normal em execução.",
        },
        {
            "evento_id": "LIVE-2026-102",
            "timestamp": "2026-11-29T09:22:10",
            "servidor_id": "srv-gaia-03",
            "utilizador_final": "bruno.costa@empresa.pt",
            "hora_atualizacao": 2,
            "dia_semana": 2,
            "utilizacao_ram": 91.4,
            "carga_cpu": 78.6,
            "freq_warnings_logs": 15,
            "codigo_log": "204",
            "mensagem_log": "ERROR [patch-agent] Consumo de memória acima de 90% após atualização.",
        },
        {
            "evento_id": "LIVE-2026-103",
            "timestamp": "2026-11-29T09:30:45",
            "servidor_id": "srv-gaia-05",
            "utilizador_final": "carla.mendes@empresa.pt",
            "hora_atualizacao": 14,
            "dia_semana": 3,
            "utilizacao_ram": 76.2,
            "carga_cpu": 82.0,
            "freq_warnings_logs": 13,
            "codigo_log": "307",
            "mensagem_log": "ERROR [net-gateway] Pool de ligações excedeu tempo limite (30000ms).",
        },
        {
            "evento_id": "LIVE-2026-104",
            "timestamp": "2026-11-29T09:41:02",
            "servidor_id": "srv-gaia-02",
            "utilizador_final": "diogo.ferreira@empresa.pt",
            "hora_atualizacao": 3,
            "dia_semana": 6,
            "utilizacao_ram": 86.0,
            "carga_cpu": 84.5,
            "freq_warnings_logs": 16,
            "codigo_log": "512",
            "mensagem_log": "CRITICAL [tls-auth] Falha no handshake TLS / certificado expirado na API interna.",
        },
        {
            "evento_id": "LIVE-2026-105",
            "timestamp": "2026-11-29T09:49:33",
            "servidor_id": "srv-gaia-07",
            "utilizador_final": "ines.martins@empresa.pt",
            "hora_atualizacao": 1,
            "dia_semana": 5,
            "utilizacao_ram": 81.5,
            "carga_cpu": 88.1,
            "freq_warnings_logs": 18,
            "codigo_log": "618",
            "mensagem_log": "CRITICAL [storage-io] Fila de escrita NVMe saturada (>95% I/O wait).",
        },
        {
            "evento_id": "LIVE-2026-106",
            "timestamp": "2026-11-29T09:58:12",
            "servidor_id": "srv-gaia-04",
            "utilizador_final": "ana.silva@empresa.pt",
            "hora_atualizacao": 11,
            "dia_semana": 4,
            "utilizacao_ram": 63.0,
            "carga_cpu": 59.5,
            "freq_warnings_logs": 7,
            "codigo_log": "999",
            "mensagem_log": "WARN [kernel-mon] Comportamento intermitente sem correspondência prévia.",
        },
    ]
