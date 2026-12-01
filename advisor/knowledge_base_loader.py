
from pathlib import Path

import pandas as pd
import numpy as np
import json


PROJECT_DIR = Path(__file__).resolve().parent.parent


class KnowledgeBase:

    def __init__(self, project_dir=None):

        self.project_dir = (
            Path(project_dir)
            if project_dir is not None
            else PROJECT_DIR
        )

        self.data_dir = self.project_dir / "data"
        self.config_dir = self.project_dir / "configs"

        self.candidates = pd.read_csv(
            self.data_dir / "advisor_knowledge_base.csv"
        )

        self.models = pd.read_csv(
            self.data_dir / "models.csv"
        )

        self.training = pd.read_csv(
            self.data_dir / "training_configurations.csv"
        )

        self.deployment = pd.read_csv(
            self.data_dir / "deployment_benchmarks.csv"
        )

        self.hyperparameters = pd.read_csv(
            self.data_dir / "hyperparameter_experiments.csv"
        )

        with open(
            self.data_dir / "advisor_settings.json"
        ) as f:
            self.settings = json.load(f)

        with open(
            self.config_dir / "normalization_reference.json"
        ) as f:
            self.normalization = json.load(f)

        self.validate()

    def validate(self):

        required_columns = [
            "candidate_id",
            "configuration_id",
            "candidate_type",
            "model",
            "model_id",
            "method",
            "ranking_f1",
            "ranking_accuracy",
            "quality_score",
            "measured_vram_gib",
            "estimated_vram_gib",
            "speed_metric",
            "speed_metric_unit"
        ]

        missing = set(required_columns) - set(
            self.candidates.columns
        )

        if missing:
            raise ValueError(
                f"Missing columns: {missing}"
            )

        if not self.candidates["candidate_id"].is_unique:
            raise ValueError("Duplicate candidate IDs.")

        if not self.candidates[
            required_columns
        ].notna().all().all():
            raise ValueError("Missing ranking values.")

        numeric_columns = [
            "ranking_f1",
            "ranking_accuracy",
            "quality_score",
            "measured_vram_gib",
            "estimated_vram_gib",
            "speed_metric"
        ]

        if not np.isfinite(
            self.candidates[numeric_columns]
            .to_numpy(dtype=float)
        ).all():
            raise ValueError("Non-finite ranking metrics.")

        for column in [
            "ranking_f1",
            "ranking_accuracy",
            "quality_score"
        ]:
            if not self.candidates[column].between(0, 1).all():
                raise ValueError(
                    f"Invalid quality range: {column}"
                )

        for column in [
            "measured_vram_gib",
            "estimated_vram_gib",
            "speed_metric"
        ]:
            if not self.candidates[column].gt(0).all():
                raise ValueError(
                    f"Invalid resource metric: {column}"
                )

        if any(
            "heldout" in column.lower()
            for column in self.candidates.columns
        ):
            raise ValueError(
                "Held-out metrics cannot enter ranking data."
            )

        if self.candidates["method"].eq("Baseline").any():
            raise ValueError(
                "Baseline cannot be a recommendation candidate."
            )

        if not self.candidates["configuration_id"].isin(
            self.training["configuration_id"]
        ).all():
            raise ValueError("Invalid configuration reference.")

        if not self.candidates["model_id"].isin(
            self.models["model_id"]
        ).all():
            raise ValueError("Invalid model reference.")

        expected_counts = {
            "training": 16,
            "deployment": 12
        }

        actual_counts = (
            self.candidates["candidate_type"]
            .value_counts()
            .to_dict()
        )

        if actual_counts != expected_counts:
            raise ValueError(
                f"Unexpected candidate counts: {actual_counts}"
            )

        margin = self.settings["memory_safety_margin"]

        if not np.allclose(
            self.candidates["estimated_vram_gib"],
            self.candidates["measured_vram_gib"] * (1 + margin)
        ):
            raise ValueError("Memory estimates inconsistent.")

        return True

    def get_candidates(self, mode):

        if mode not in ["training", "deployment"]:
            raise ValueError(
                "Mode must be training or deployment."
            )

        return self.candidates[
            self.candidates["candidate_type"] == mode
        ].copy()

    def summary(self):

        return {
            "models": len(self.models),
            "training_configurations": len(self.training),
            "training_candidates": len(
                self.get_candidates("training")
            ),
            "deployment_candidates": len(
                self.get_candidates("deployment")
            ),
            "hyperparameter_experiments": len(
                self.hyperparameters
            ),
            "total_candidates": len(self.candidates)
        }
