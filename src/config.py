"""
QLoRA fine-tuning configuration for English2MMD-7b.
Model: Qwen/Qwen2.5-Coder-7B-Instruct
Task:  English natural language → Mermaid diagram
"""

from dataclasses import dataclass, field
from typing import Optional


@dataclass
class ModelConfig:
    base_model: str = "Qwen/Qwen2.5-Coder-7B-Instruct"
    max_seq_length: int = 2048
    dtype: str = "float16"


@dataclass
class QLoRAConfig:
    # 4-bit quantization
    load_in_4bit: bool = True
    bnb_4bit_quant_type: str = "nf4"
    bnb_4bit_compute_dtype: str = "float16"
    bnb_4bit_use_double_quant: bool = True

    # LoRA adapter
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    target_modules: list = field(default_factory=lambda: [
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj"
    ])
    bias: str = "none"
    task_type: str = "CAUSAL_LM"


@dataclass
class TrainingConfig:
    output_dir: str = "./checkpoints"
    num_train_epochs: int = 3
    per_device_train_batch_size: int = 2
    per_device_eval_batch_size: int = 2
    gradient_accumulation_steps: int = 8       # effective batch = 16
    gradient_checkpointing: bool = True
    learning_rate: float = 2e-4
    weight_decay: float = 0.001
    warmup_ratio: float = 0.03
    lr_scheduler_type: str = "cosine"
    logging_steps: int = 10
    save_strategy: str = "epoch"
    eval_strategy: str = "epoch"
    load_best_model_at_end: bool = True
    fp16: bool = True
    max_grad_norm: float = 0.3
    group_by_length: bool = True
    report_to: str = "none"


@dataclass
class DataConfig:
    data_dir: str = "./data"
    train_file: str = "train.jsonl"
    eval_file: str = "eval.jsonl"
    max_samples: Optional[int] = None


# System prompt for English → Mermaid task
SYSTEM_PROMPT = (
    "You are an expert at converting natural language descriptions of "
    "programmatic or system architectures into Mermaid diagrams. "
    "Generate valid, well-structured Mermaid diagram syntax. "
    "Use flowchart, sequence, stateDiagram, or classDiagram as appropriate. "
    "Output only the Mermaid code block, nothing else."
)
