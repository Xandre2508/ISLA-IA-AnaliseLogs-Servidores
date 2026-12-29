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

# De onde vêm: constantes vêm de `config/settings.py`; KB de `src/knowledge_base.py`;
# criação da RF de `src/modeling.py` e hash SHA-256 de `src/preprocessing.py`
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
    """Orquestra a aprendizagem contínua: lê fila -> valida -> retreina -> Quality Gate."""

    def __init__(
        self,
        knowledge_base: KnowledgeBase,
        unknown_logs_path: Path = UNKNOWN_LOGS_PATH,
        human_resolved_path: Path = HUMAN_RESOLVED_PATH,
    ) -> None:
        # `self.kb`: referência à Base de Conhecimento ativa para guardar novas soluções
        # `self.unknown_logs_path`: ficheiro `.jsonl` onde o `LogMonitorAI` guardou erros inéditos
        # `self.human_resolved_path`: CSV onde ficam guardados os novos exemplos validados
        self.kb = knowledge_base
        self.unknown_logs_path = Path(unknown_logs_path)
        self.human_resolved_path = Path(human_resolved_path)

    def ler_fila_pendentes(self) -> list[dict[str, Any]]:
        """Lê todos os eventos desconhecidos guardados em `unknown_logs_queue.jsonl`."""
        if not self.unknown_logs_path.exists():
            return []
        with self.unknown_logs_path.open("r", encoding="utf-8") as f:
            return [json.loads(linha.strip()) for linha in f if linha.strip()]

    @staticmethod
    def validar_registo_contra_envenenamento(registo: dict[str, Any]) -> None:
        """Bloqueia dados impossíveis ou ataques de Data Poisoning antes do retreino."""
        # De onde vem: Chamado para cada registo real e cada variação sintética antes de entrar no CSV
        # Porquê: Impede que valores inválidos (RAM=999%, CPU=-5%, hora=25, rótulo=2) corrompam a IA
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
        """Gera 18 variações controladas ao redor do novo erro validado pelos engenheiros."""
        # Porquê `zlib.crc32`: Calcula um deslocamento fixo para cada código de erro para ser 100% reprodutível
        # Porquê gerar variações: 1 único exemplo novo entre 1500 antigos não chega para a RF nem para 5-Fold CV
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
        """Atualiza a KB com soluções humanas, valida anti-poisoning e expande amostras."""
        novos_registos: list[dict[str, Any]] = []
        codigos_aprendidos: list[str] = []

        for reg in pendentes:
            cod = str(reg["codigo_log"])
            if cod not in resolucoes_humanas:
                continue  # Ignora se a equipa ainda não analisou este código

            res = resolucoes_humanas[cod]
            alvo_confirmado = int(res["estado_confirmado"])  # 1 = Falha confirmada, 0 = Falso alarme

            # 1. Se tiver solução prática, guarda o novo código na Base de Conhecimento (`knowledge_base.json`)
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

            # 2. Valida o registo real contra envenenamento e adiciona-o ao lote de treino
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

            # 3. Gera e valida as 18 variações de laboratório para generalizar o padrão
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
        """Executa o retreinamento completo com validação CV, Quality Gate e teste out-of-fold."""
        # De onde vêm todos os parâmetros:
        # - `df_historico`: os 1500 registos base vindos de `logs_servidor.csv`
        # - `resolucoes_humanas`: respostas humanas (`titulo`, `causa_raiz`, `passos_solucao`, `estado_confirmado`)
        # - `best_rf_params`: melhores parâmetros encontrados pelo `GridSearchCV` em `src/modeling.py`
        pendentes = self.ler_fila_pendentes()
        if not pendentes:
            raise RuntimeError("Não existem logs desconhecidos pendentes para analisar.")

        novos_registos, codigos_aprendidos = self._preparar_novos_registos(
            pendentes=pendentes, resolucoes_humanas=resolucoes_humanas, seed=seed
        )

        # Grava os novos exemplos validados em CSV para auditoria e cálculo de SHA-256
        df_novos = pd.DataFrame(novos_registos)
        self.human_resolved_path.parent.mkdir(parents=True, exist_ok=True)
        df_novos.to_csv(self.human_resolved_path, index=False)

        # Concatena o histórico original + novos registos validados num só dataset de retreino
        cols = FEATURE_COLUMNS + [TARGET_COLUMN]
        df_hist_clean = df_historico[cols].assign(codigo_log=lambda d: d["codigo_log"].astype(str))
        df_novos_clean = df_novos[cols].assign(codigo_log=lambda d: d["codigo_log"].astype(str))
        df_expandido = pd.concat([df_hist_clean, df_novos_clean], ignore_index=True)

        cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=seed)
        # Remove prefixo "clf__" do GridSearchCV para passar direto ao RandomForestClassifier
        rf_params_clean = {k.replace("clf__", ""): v for k, v in best_rf_params.items()}

        # Compara 5-Fold CV ANTES vs DEPOIS de juntar os novos registos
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

        # Quality Gate: trava promoção se o novo modelo perder mais de 1.5 pp no Recall ou F1 em CV
        aprovado_quality_gate = (recall_depois >= recall_antes - 0.015) and (f1_depois >= f1_antes - 0.015)

        # Avaliação honesta (out-of-fold) nos novos códigos: mede acerto quando ficam no fold de validação
        oof_preds = cross_val_predict(
            criar_pipeline_random_forest(seed=seed, **rf_params_clean), X_exp, y_exp, cv=cv, n_jobs=1
        )
        oof_novos = oof_preds[len(df_historico):]
        y_novos_eval = df_novos[TARGET_COLUMN].astype(int)

        # Limpa a fila de pendentes apenas depois de passar com segurança pelo Quality Gate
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
            "cobertura_novos_antes": 0.0,  # Antes do ciclo humano a cobertura nos inéditos é 0%
            "cobertura_novos_depois": round(float(recall_score(y_novos_eval, oof_novos, zero_division=0)), 4),
            "f1_novos_depois": round(float(f1_score(y_novos_eval, oof_novos, zero_division=0)), 4),
            "avaliacao_novos_codigos_metodo": "out_of_fold_5fold_cv",
            "aprovado_quality_gate": aprovado_quality_gate,
            "modelo_retreinado": modelo_novo,
        }
