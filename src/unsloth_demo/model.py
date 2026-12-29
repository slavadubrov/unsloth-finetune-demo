"""Model loading and saving utilities.

This module handles loading the base model with Unsloth optimizations,
applying LoRA adapters, and saving in various formats.
"""

import shutil
from pathlib import Path

from unsloth import FastLanguageModel

from .config import (
    CHAT_TEMPLATE_PATH,
    LORA_ALPHA,
    LORA_DROPOUT,
    LORA_R,
    LORA_TARGET_MODULES,
    MAX_SEQ_LENGTH,
    MODEL_NAME,
    MODEL_REVISION,
    RANDOM_SEED,
)


def load_model_and_tokenizer(
    model_name: str = MODEL_NAME,
    max_seq_length: int = MAX_SEQ_LENGTH,
    load_in_4bit: bool = True,
):
    """Load base model with Unsloth optimizations and LoRA adapters.

    Args:
        model_name: HuggingFace model identifier or local path.
        max_seq_length: Maximum sequence length.
        load_in_4bit: Enable 4-bit quantization for memory efficiency.

    Returns:
        Tuple of (model, tokenizer) with LoRA adapters applied.
    """
    print(f"Loading {model_name}...")

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=model_name,
        max_seq_length=max_seq_length,
        dtype=None,  # Auto-detect
        load_in_4bit=load_in_4bit,
        revision=MODEL_REVISION if model_name == MODEL_NAME else None,
        trust_remote_code=False,
    )
    # Training rows, the saved tokenizer, and vLLM all use this one template.
    tokenizer.chat_template = CHAT_TEMPLATE_PATH.read_text()

    # Add LoRA adapters
    model = FastLanguageModel.get_peft_model(
        model,
        r=LORA_R,
        target_modules=LORA_TARGET_MODULES,
        lora_alpha=LORA_ALPHA,
        lora_dropout=LORA_DROPOUT,
        bias="none",
        use_gradient_checkpointing="unsloth",
        random_state=RANDOM_SEED,
    )

    return model, tokenizer


def load_model_for_inference(
    model_path: str,
    max_seq_length: int = MAX_SEQ_LENGTH,
    load_in_4bit: bool = True,
):
    """Load a fine-tuned model for inference.

    Args:
        model_path: Path to fine-tuned model (LoRA adapter or merged).
        max_seq_length: Maximum sequence length.
        load_in_4bit: Enable 4-bit quantization.

    Returns:
        Tuple of (model, tokenizer) ready for inference.
    """
    print(f"Loading model from: {model_path}")

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=model_path,
        max_seq_length=max_seq_length,
        load_in_4bit=load_in_4bit,
    )
    FastLanguageModel.for_inference(model)

    return model, tokenizer


def save_lora_adapter(model, tokenizer, output_dir: str):
    """Save LoRA adapter weights only.

    This saves only the trained adapter weights, not the base model.

    Args:
        model: Fine-tuned model with LoRA adapters.
        tokenizer: Associated tokenizer.
        output_dir: Directory to save adapter weights.
    """
    print(f"Saving LoRA adapter to {output_dir}...")
    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    print("✓ Saved LoRA adapter")


def save_merged_model(model, tokenizer, output_dir: str):
    """Merge LoRA weights into base model and save.

    Creates a standalone 16-bit model that does not need the base model at load time.

    Args:
        model: Fine-tuned model with LoRA adapters.
        tokenizer: Associated tokenizer.
        output_dir: Base directory (will append '-merged').
    """
    merged_output = f"{output_dir}-merged"
    print(f"Merging and saving to {merged_output}...")
    model.save_pretrained_merged(merged_output, tokenizer, save_method="merged_16bit")
    print("✓ Saved merged model")


def save_gguf(model, tokenizer, output_dir: str, quantization: str = "q4_k_m"):
    """Merge the adapter and convert the model to one GGUF file for llama.cpp.

    Args:
        model: Fine-tuned model with LoRA adapters.
        tokenizer: Associated tokenizer.
        output_dir: Base directory (will append '-gguf').
        quantization: Quantization method (q4_k_m, q5_k_m, q8_0, f16).
    """
    gguf_output = Path(f"{output_dir}-gguf")
    print(f"Exporting to GGUF ({quantization}) at {gguf_output}...")
    export = model.save_pretrained_gguf(
        str(gguf_output), tokenizer, quantization_method=quantization
    )

    # Unsloth leaves only the merged model in this folder. The GGUF file goes to a second folder,
    # "<folder>_gguf", so move everything from there.
    if not export["gguf_files"]:
        raise RuntimeError("Unsloth wrote no GGUF file")
    second_folder = Path(export["gguf_directory"])
    for file in second_folder.iterdir():
        shutil.move(file, gguf_output / file.name)
        print(f"✓ Saved {gguf_output / file.name}")
    second_folder.rmdir()
