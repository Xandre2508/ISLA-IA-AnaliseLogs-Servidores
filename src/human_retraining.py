"""Módulo Human-in-the-Loop (HITL): validação anti-poisoning e retreinamento seguro."""

from __future__ import annotations

import json
import zlib
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, recall_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_validate

# DE ONDE VÊM: Constantes vêm de `config/settings.py`; KB de `src/knowledge_base.py`;
# criação da RF de `src/modeling.py` e hash SHA-256 de `src/preprocessing.py`.
from config.settings import (
    CV_FOLDS,
    FEATURE_COLUMNS,
    HUMAN_RESOLVED_PATH,
    RANDOM_SEED,
    TARGET_COLUMN,
    UNKNOWN_LOGS_PATH,
)
from src.knowledge_base import KnowledgeBase
from src.modeling import SCORING_METRICS, criar_pipeline_random_forest
from src.preprocessing import calcular_sha256


class CicloRetreinoHumano:
    """Fecha o ciclo de aprendizagem: lê erros inéditos -> valida -> retreina -> Quality Gate."""

    def __init__(
        self,
        knowledge_base: KnowledgeBase,
        unknown_logs_path: Path = UNKNOWN_LOGS_PATH,
        human_resolved_path: Path = HUMAN_RESOLVED_PATH,
    ) -> None:
        self.kb = knowledge_base
        self.unknown_logs_path = Path(unknown_logs_path)
        self.human_resolved_path = Path(human_resolved_path)

    def ler_fila_pendentes(self) -> list[dict[str, Any]]:
        """Lê de `unknown_logs_queue.jsonl` os logs que aguardam análise da equipa técnica."""
        if not self.unknown_logs_path.exists():
            return []
        with self.unknown_logs_path.open("r", encoding="utf-8") as f:
            return [json.loads(linha.strip()) for linha in f if linha.strip()]

    @staticmethod
    def validar_registo_contra_envenenamento(registo: dict[str, Any]) -> None:
        """Trava dados corrompidos ou ataques de Data Poisoning antes do retreino.

        DE ONDE VEM: Cada registo validado antes de entrar em `df_novos`.
        PORQUÊ: Impede que RAM=999%, CPU negativo, hora=25 ou rótulo=2 estraguem o modelo.
        """
        ram = float(registo["utilizacao_ram"])
        cpu = float(registo["carga_cpu"])
        warn = int(registo["freq_warnings_logs"])
        hora = int(registo["hora_atualizacao"])
        dia = int(registo["dia_semana"])
        alvo = int(registo[TARGET_COLUMN])

        if not (0.0 <= ram <= 100.0):
            raise ValueError(f"RAM fora dos limites físicos (0-100): {ram}")
        if not (0.0 <= cpu <= 100.0):
            raise ValueError(f"CPU fora dos limites físicos (0-100): {cpu}")
        if not (0 <= warn <= 200):
            raise ValueError(f"Frequência de warnings inválida: {warn}")
        if not (0 <= hora <= 23) or not (0 <= dia <= 6):
            raise ValueError("Variáveis temporais inválidas.")
        if alvo not in (0, 1):
            raise ValueError(f"Rótulo inválido (esperado 0 ou 1): {alvo}")

    @staticmethod
    def gerar_exemplos_sinteticos_do_novo_erro(
        registo_base: dict[str, Any],
        estado_confirmado: int,
        n_variacoes: int = 18,
        seed: int = RANDOM_SEED,
    ) -> list[dict[str, Any]]:
        """Cria 18 variações controladas ao redor de um incidente inédito analisado por humanos.

        PORQUÊ: 1 único registo perdido no meio de 1500 linhas não chega para a Random Forest
        generalizar nem para dividir em 5 folds de CV. `zlib.crc32` torna o ruído determinístico.
        """
        seed_codigo = seed + (zlib.crc32(str(registo_base["codigo_log"]).encode("utf-8")) % 1000)
        rng = np.random.default_rng(seed_codigo)

        exemplos = []
        for idx in range(n_variacoes):
            ram = round(float(np.clip(registo_base["utilizacao_ram"] + rng.normal(0, 4.5), 25.0, 99.5)), 1)
            cpu = round(float(np.clip(registo_base["carga_cpu"] + rng.normal(0, 5.5), 15.0, 99.5)), 1)
            warn = int(np.clip(registo_base["freq_warnings_logs"] + rng.integers(-3, 4), 1, 28))
            hora = int((registo_base["hora_atualizacao"] + rng.integers(-2, 3)) % 24)
            dia = int(rng.integers(0, 7))
            exemplos.append(
                {
                    "evento_id": f"{registo_base.get('evento_id', 'NEW')}-LAB-{idx + 1:02d}",
                    "servidor_id": registo_base.get("servidor_id", "srv-gaia-lab"),
                    "utilizador_final": registo_base.get("utilizador_final", "suporte@empresa.pt"),
                    "hora_atualizacao": hora,
                    "dia_semana": dia,
                    "utilizacao_ram": ram,
                    "carga_cpu": cpu,
                    "freq_warnings_logs": warn,
                    "codigo_log": str(registo_base["codigo_log"]),
                    "mensagem_log": registo_base.get("mensagem_log", ""),
                    TARGET_COLUMN: int(estado_confirmado),
                }
            )
        return exemplos

    def _preparar_novos_registos(
        self,
        pendentes: list[dict[str, Any]],
        resolucoes_humanas: dict[str, dict[str, Any]],
        seed: int,
    ) -> tuple[list[dict[str, Any]], list[str]]:
        """Atualiza a KB com soluções humanas e valida todos os novos registos anti-poisoning."""
        novos_registos: list[dict[str, Any]] = []
        codigos_aprendidos: list[str] = []

        for reg in pendentes:
            cod = str(reg["codigo_log"])
            if cod not in resolucoes_humanas:
                continue

            res = resolucoes_humanas[cod]
            alvo_confirmado = int(res["estado_confirmado"])

            # Grava na Base de Conhecimento se for um erro novo com passos práticos
            if not self.kb.erro_conhecido(cod) and res.get("passos_solucao"):
                self.kb.registar_solucao_humana(
                    codigo_log=cod,
                    titulo=res["titulo"],
                    severidade=res["severidade"],
                    causa_raiz=res["causa_raiz"],
                    mensagem_utilizador_final=res["mensagem_utilizador_final"],
                    passos_solucao=res["passos_solucao"],
                )
                codigos_aprendidos.append(cod)

            reg_validado = {
                "evento_id": reg["evento_id"],
                "servidor_id": reg["servidor_id"],
                "utilizador_final": reg["utilizador_final"],
                "hora_atualizacao": int(reg["hora_atualizacao"]),
                "dia_semana": int(reg["dia_semana"]),
                "utilizacao_ram": float(reg["utilizacao_ram"]),
                "carga_cpu": float(reg["carga_cpu"]),
                "freq_warnings_logs": int(reg["freq_warnings_logs"]),
                "codigo_log": cod,
                "mensagem_log": reg.get("mensagem_log", ""),
                TARGET_COLUMN: alvo_confirmado,
            }
            self.validar_registo_contra_envenenamento(reg_validado)
            novos_registos.append(reg_validado)

            if res.get("gerar_variacoes_staging", True):
                for var in self.gerar_exemplos_sinteticos_do_novo_erro(
                    reg_validado, estado_confirmado=alvo_confirmado, seed=seed
                ):
                    self.validar_registo_contra_envenenamento(var)
                    novos_registos.append(var)

        return novos_registos, codigos_aprendidos

    def executar_ciclo_retreino(
        self,
        df_historico: pd.DataFrame,
        resolucoes_humanas: dict[str, dict[str, Any]],
        best_rf_params: dict[str, Any],
        seed: int = RANDOM_SEED,
    ) -> dict[str, Any]:
        """Executa análise humana, retreino CV, Quality Gate e validação out-of-fold.

        DE ONDE VÊM:
        - `df_historico`: os 1500 logs iniciais de `logs_servidor.csv`.
        - `resolucoes_humanas`: respostas dos engenheiros para os códigos desconhecidos na fila.
        - `best_rf_params`: melhores hiperparâmetros vindos de `treinar_e_afinar_modelos()` (`src/modeling.py`).
        """
        pendentes = self.ler_fila_pendentes()
        if not pendentes:
            raise RuntimeError("Não existem logs desconhecidos pendentes para analisar.")

        novos_registos, codigos_aprendidos = self._preparar_novos_registos(
            pendentes=pendentes, resolucoes_humanas=resolucoes_humanas, seed=seed
        )

        # Persiste os registos validados por humanos em CSV para auditoria e SHA-256
        df_novos = pd.DataFrame(novos_registos)
        self.human_resolved_path.parent.mkdir(parents=True, exist_ok=True)
        df_novos.to_csv(self.human_resolved_path, index=False)

        # Junta os dados históricos originais + os novos exemplos validados
        cols = FEATURE_COLUMNS + [TARGET_COLUMN]
        df_hist_clean = df_historico[cols].assign(codigo_log=lambda d: d["codigo_log"].astype(str))
        df_novos_clean = df_novos[cols].assign(codigo_log=lambda d: d["codigo_log"].astype(str))
        df_expandido = pd.concat([df_hist_clean, df_novos_clean], ignore_index=True)

        cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=seed)
        # Remove o prefixo "clf__" vindo do GridSearchCV para passar direto ao RandomForestClassifier
        rf_params_clean = {k.replace("clf__", ""): v for k, v in best_rf_params.items()}

        # Avalia em 5-Fold CV ANTES vs DEPOIS de incorporar os novos dados
        X_hist, y_hist = df_hist_clean[FEATURE_COLUMNS], df_hist_clean[TARGET_COLUMN].astype(int)
        cv_antes = cross_validate(
            criar_pipeline_random_forest(seed=seed, **rf_params_clean),
            X_hist, y_hist, cv=cv, scoring=SCORING_METRICS, n_jobs=1,
        )

        X_exp, y_exp = df_expandido[FEATURE_COLUMNS], df_expandido[TARGET_COLUMN].astype(int)
        modelo_novo = criar_pipeline_random_forest(seed=seed, **rf_params_clean)
        cv_depois = cross_validate(modelo_novo, X_exp, y_exp, cv=cv, scoring=SCORING_METRICS, n_jobs=1)
        modelo_novo.fit(X_exp, y_exp)

        recall_antes = float(np.mean(cv_antes["test_recall"]))
        recall_depois = float(np.mean(cv_depois["test_recall"]))
        f1_antes = float(np.mean(cv_antes["test_f1"]))
        f1_depois = float(np.mean(cv_depois["test_f1"]))

        # PORQUÊ Quality Gate: Só promove o modelo se não piorar Recall nem F1 acima de 1.5 pp
        aprovado_quality_gate = (recall_depois >= recall_antes - 0.015) and (f1_depois >= f1_antes - 0.015)

        # Prova honesta (out-of-fold): mede se cada novo registo é bem previsto sem estar no treino do fold
        oof_preds = cross_val_predict(
            criar_pipeline_random_forest(seed=seed, **rf_params_clean), X_exp, y_exp, cv=cv, n_jobs=1
        )
        oof_novos = oof_preds[len(df_historico):]
        y_novos_eval = df_novos[TARGET_COLUMN].astype(int)

        if aprovado_quality_gate and self.unknown_logs_path.exists():
            self.unknown_logs_path.write_text("", encoding="utf-8")

        return {
            "n_logs_pendentes_processados": len(pendentes),
            "n_registos_adicionados_treino": len(df_novos),
            "codigos_aprendidos": sorted(set(codigos_aprendidos)),
            "sha256_human_resolved": calcular_sha256(self.human_resolved_path),
            "recall_cv_antes": round(recall_antes, 4),
            "recall_cv_depois": round(recall_depois, 4),
            "f1_cv_antes": round(f1_antes, 4),
            "f1_cv_depois": round(f1_depois, 4),
            "cobertura_novos_antes": 0.0,
            "cobertura_novos_depois": round(float(recall_score(y_novos_eval, oof_novos, zero_division=0)), 4),
            "f1_novos_depois": round(float(f1_score(y_novos_eval, oof_novos, zero_division=0)), 4),
            "avaliacao_novos_codigos_metodo": "out_of_fold_5fold_cv",
            "aprovado_quality_gate": aprovado_quality_gate,
            "modelo_retreinado": modelo_novo,
        }
