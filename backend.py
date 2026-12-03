
from pathlib import Path
import json

from advisor.advisor_engine import AdvisorEngine
from advisor.knowledge_base_loader import KnowledgeBase

from advisor.hardware_detector import (
    detect_hardware,
    manual_hardware_profile
)

from advisor.explainability import (
    explain_recommendation
)

from advisor.config_generator import (
    generate_configuration
)

from advisor.code_generator import (
    generate_huggingface_code
)


class ApplicationBackend:

    def __init__(self, project_dir=None):

        self.project_dir = Path(
            project_dir or Path(__file__).resolve().parent
        )

        self.engine = AdvisorEngine(self.project_dir)

        self.kb = KnowledgeBase(self.project_dir)

        self.settings = json.loads(
            (
                self.project_dir
                / "configs"
                / "application_settings.json"
            ).read_text()
        )

    def detect(self):

        return detect_hardware()

    def manual_profile(
        self,
        gpu_name,
        available_vram_gib,
        total_vram_gib=None
    ):

        return manual_hardware_profile(
            gpu_name=gpu_name,
            available_vram_gib=available_vram_gib,
            total_vram_gib=total_vram_gib
        )

    def candidates(self, mode):

        return self.kb.get_candidates(mode).copy()

    def recommend(
        self,
        hardware_profile,
        mode="training",
        priority="balanced",
        minimum_f1=0.90,
        max_training_minutes=None,
        max_latency_ms=None,
        allowed_models=None,
        allowed_methods=None,
        allowed_precisions=None,
        gpu_index=0,
        custom_weights=None
    ):

        response = self.engine.recommend(
            hardware_profile=hardware_profile,
            mode=mode,
            priority=priority,
            minimum_f1=minimum_f1,
            max_training_minutes=max_training_minutes,
            max_latency_ms=max_latency_ms,
            allowed_models=allowed_models,
            allowed_methods=allowed_methods,
            allowed_precisions=allowed_precisions,
            gpu_index=gpu_index,
            policy="unified",
            top_k=28,
            custom_weights=custom_weights
        )

        explanation = explain_recommendation(response)

        output = {
            "response": response,
            "explanation": explanation,
            "configuration": None,
            "generated_code": None
        }

        if response["status"] == "success":

            configuration = generate_configuration(
                response,
                self.kb
            )

            configuration["optimization_weights"] = (
                response["optimization_weights"]
            )

            # Normalize bitsandbytes quantization names.
            for key in [
                "training_quantization",
                "deployment_config"
            ]:

                section = configuration.get(key)

                if isinstance(section, dict):

                    for field in [
                        "bnb_4bit_quant_type",
                        "quantization_type"
                    ]:

                        if isinstance(section.get(field), str):

                            section[field] = (
                                section[field].lower()
                            )

            generated_code = generate_huggingface_code(
                configuration
            )

            # Ensure generated NF4 literals use lowercase.
            generated_code = (
                generated_code
                .replace('"NF4"', '"nf4"')
                .replace("'NF4'", "'nf4'")
            )

            compile(
                generated_code,
                "generated_configuration.py",
                "exec"
            )

            output["configuration"] = configuration

            output["generated_code"] = generated_code

        return output
