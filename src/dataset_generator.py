"""Gerador reprodutível do dataset histórico de logs de servidor e eventos de produção."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

# De onde vêm: `DATASET_PATH` (`data/logs_servidor.csv`), `DATA_DIR` e `RANDOM_SEED` (42) vêm de `config/settings.py`
# Porquê: Centralizar caminhos e semente garante exatamente os mesmos resultados em qualquer PC
from config.settings import DATASET_PATH, DATA_DIR, RANDOM_SEED

# O que faz: Mapa que associa cada código inicial à mensagem textual de log correspondente
LOG_MESSAGES_BY_CODE: dict[str, str] = {
    "100": "INFO [srv-agent] Verificação periódica concluída; serviços operacionais.",
    "204": "ERROR [patch-agent] Crescimento anómalo de heap / Memory Leak detetado.",
    "307": "ERROR [net-gateway] Timeout na ligação ao pool de base de dados e DNS.",
    "409": "ERROR [sync-worker] Conflito de bloqueio (Deadlock) entre threads de escrita.",
    "999": "WARN [kernel-mon] Assinatura anómala não catalogada no fluxo de telemetria.",
}

# O que faz: Perfis estatísticos por código -> (média_RAM, dp_RAM, média_CPU, dp_CPU, média_warnings)
# Porquê: Evita repetir vários `if/elif` e simula comportamentos realistas (ex.: erro 204 consome muita RAM)
_PERFIS_TELEMETRIA: dict[str, tuple[float, float, float, float, float]] = {
    "100": (56.0, 17.5, 46.0, 18.0, 3.6),   # Rotina normal -> recursos moderados
    "204": (78.5, 11.5, 62.0, 15.0, 9.5),   # Memory Leak -> RAM elevada
    "307": (66.0, 14.0, 70.0, 16.0, 9.8),   # Timeout rede/BD -> CPU + warnings elevados
    "409": (72.0, 13.5, 76.0, 14.0, 8.8),   # Deadlock -> CPU e RAM elevados
}
_PERFIL_RARO_DEFAULT = (74.0, 14.5, 73.0, 15.0, 10.5)  # Perfil base para código raro 999


def gerar_dataset_historico(
    n_amostras: int = 1500,
    seed: int = RANDOM_SEED,
    output_path: Path = DATASET_PATH,
) -> pd.DataFrame:
    """Gera e grava em CSV o dataset histórico rotulado (`logs_servidor.csv`)."""
    # `rng`: gerador de números aleatórios com semente fixa (`seed=42` vindo de `config/settings.py`)
    # Porquê: Com semente fixa, gera sempre exatamente os mesmos 1500 logs e o mesmo SHA-256
    rng = np.random.default_rng(seed)

    # Sortea horas (0-23h) com maior peso no horário laboral e janela noturna de manutenção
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
    dia_semana = rng.integers(0, 7, size=n_amostras)  # 0=Seg a 6=Dom

    # Sortea códigos com predominância de rotina (62% código 100) para imitar servidores reais desbalanceados
    codigos_lista = np.array(["100", "204", "307", "409", "999"])
    pesos_codigos = np.array([0.62, 0.14, 0.11, 0.09, 0.04])
    codigo_log = rng.choice(codigos_lista, size=n_amostras, p=pesos_codigos)

    # Cria vetores vazios e preenche RAM, CPU e Warnings segundo o perfil de cada código
    utilizacao_ram = np.zeros(n_amostras, dtype=float)
    carga_cpu = np.zeros(n_amostras, dtype=float)
    freq_warnings = np.zeros(n_amostras, dtype=int)
    for idx, cod in enumerate(codigo_log):
        ram_m, ram_sd, cpu_m, cpu_sd, warn_lam = _PERFIS_TELEMETRIA.get(cod, _PERFIL_RARO_DEFAULT)
        utilizacao_ram[idx] = rng.normal(ram_m, ram_sd)
        carga_cpu[idx] = rng.normal(cpu_m, cpu_sd)
        freq_warnings[idx] = rng.poisson(warn_lam)

    # Garante limites físicos plausíveis (`np.clip` impede valores negativos ou >100%)
    utilizacao_ram = np.clip(np.round(utilizacao_ram, 1), 20.0, 99.5)
    carga_cpu = np.clip(np.round(carga_cpu, 1), 10.0, 99.5)
    freq_warnings = np.clip(freq_warnings, 0, 28)

    # Termos não-lineares (interações combinadas de risco)
    # Porquê: Na realidade, RAM >75% + CPU >68% juntos disparam o risco muito mais que cada um isolado (justifica Random Forest!)
    fora_horas = ((hora_atualizacao <= 5) | (hora_atualizacao >= 22)).astype(float)
    fim_semana = (dia_semana >= 5).astype(float)
    sobrecarga_conjunta = ((utilizacao_ram > 75.0) & (carga_cpu > 68.0)).astype(float)
    cascata_warnings = ((utilizacao_ram > 70.0) & (freq_warnings >= 8)).astype(float)
    saturacao_noturna = ((fora_horas > 0) & (utilizacao_ram > 72.0) & (freq_warnings >= 5)).astype(float)
    saturacao_extrema = ((utilizacao_ram > 88.0) & (freq_warnings >= 6)).astype(float)
    efeito_codigo = np.where(codigo_log == "100", -0.55, np.where(codigo_log == "999", 1.10, 0.95))

    # Combina efeitos lineares + não-lineares + ruído estocástico N(0, 0.22) num logit logístico
    # Porquê ruído: Impede separação artificial a 100%, aproximando de dados reais onde existe incerteza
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
    prob_falha = 1.0 / (1.0 + np.exp(-logit))  # Converte logit numa probabilidade entre 0 e 1
    estado_servidor = (rng.random(n_amostras) < prob_falha).astype(int)  # Rótulo final: 0=Normal, 1=Falha

    # Metadados operacionais sintéticos (servidores e emails fictícios — excluídos do treino por RGPD)
    servidores = [f"srv-gaia-{i:02d}" for i in range(1, 9)]
    utilizadores = [
        "ana.silva@empresa.pt",
        "bruno.costa@empresa.pt",
        "carla.mendes@empresa.pt",
        "diogo.ferreira@empresa.pt",
        "ines.martins@empresa.pt",
    ]
    timestamps = pd.date_range("2026-09-01 00:00:00", periods=n_amostras, freq="47min")

    # Constrói tabela final e grava o CSV em disco (`output_path`)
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
    """Devolve 6 eventos simulados para testar os 3 fluxos do motor contínuo (`LogMonitorAI`)."""
    # De onde vem uso: Chamado por `src/main.py` (Passo 7) e pelos testes em `tests/test_pipeline.py`
    # O que inclui: Normal (100), Conhecidos (204, 307) e Desconhecidos/Inéditos (512, 618, 999)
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
