
from pprint import pformat


def generate_huggingface_code(config):

    training = config["mode"] == "training"

    lines = [
        "import torch",
        "from transformers import (",
        "    AutoTokenizer,",
        "    AutoModelForSequenceClassification,",
        "    BitsAndBytesConfig",
        ")",
        "from peft import (",
        "    LoraConfig,",
        "    get_peft_model,",
        "    PeftModel,",
        "    prepare_model_for_kbit_training",
        ")",
        "",
        "if not torch.cuda.is_available():",
        "    raise RuntimeError('CUDA GPU required.')",
        "",
        f"MODEL_ID = {config['hf_repository']!r}",
        "",
        "model_kwargs = {",
        "    'num_labels': 2,",
        "    'torch_dtype': torch.float16,",
        "    'device_map': {'': 0}",
        "}",
        ""
    ]

    if training:

        quantization = config["training_quantization"]

    else:

        quantization = config[
            "deployment_config"
        ]["quantization"]

    if quantization:

        lines.extend([
            f"quantization_kwargs = {pformat(quantization)}",
            "",
            "if 'bnb_4bit_compute_dtype' in quantization_kwargs:",
            "    dtype_name = str(quantization_kwargs[",
            "        'bnb_4bit_compute_dtype'",
            "    ]).replace('torch.', '')",
            "    quantization_kwargs[",
            "        'bnb_4bit_compute_dtype'",
            "    ] = getattr(torch, dtype_name)",
            "",
            "model_kwargs['quantization_config'] = (",
            "    BitsAndBytesConfig(**quantization_kwargs)",
            ")",
            ""
        ])

    tokenizer_source = (
        "MODEL_ID"
        if training
        else repr(config["adapter_artifact_path"])
    )

    lines.extend([
        f"tokenizer = AutoTokenizer.from_pretrained({tokenizer_source})",
        "",
        "if tokenizer.pad_token is None:",
        "    tokenizer.pad_token = tokenizer.eos_token",
        "",
        "model = AutoModelForSequenceClassification.from_pretrained(",
        "    MODEL_ID, **model_kwargs",
        ")",
        "",
        "model.config.pad_token_id = tokenizer.pad_token_id",
        "model.config.use_cache = False",
        ""
    ])

    if training:

        if quantization:

            lines.extend([
                "model = prepare_model_for_kbit_training(",
                "    model,",
                "    use_gradient_checkpointing=False",
                ")",
                ""
            ])

        lines.extend([
            f"peft_kwargs = {pformat(config['peft_config'])}",
            "",
            "peft_config = LoraConfig(**peft_kwargs)",
            "",
            "model = get_peft_model(model, peft_config)",
            "",
            "model.print_trainable_parameters()",
            "",
            f"training_config = {pformat(config['training_config'])}",
            "",
            "# Connect the original SST-2 dataset and training loop.",
            "# Preserve the original classifier dtype handling.",
            "# This script initializes the recommended configuration.",
            "# It does not execute a complete training experiment.",
            "",
            "print('PEFT training configuration initialized.')"
        ])

    else:

        lines.extend([
            f"ADAPTER_PATH = {config['adapter_artifact_path']!r}",
            "",
            "model = PeftModel.from_pretrained(",
            "    model,",
            "    ADAPTER_PATH,",
            "    is_trainable=False",
            ")",
            "",
            "model.eval()",
            "",
            "print('Deployment configuration initialized.')"
        ])

    return "\n".join(lines) + "\n"
