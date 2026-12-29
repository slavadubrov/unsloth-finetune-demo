"""`train` and the exports with a tiny random model. No GPU, no Unsloth and no model download."""

import importlib
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("torch")

from datasets import Dataset
from peft import LoraConfig, get_peft_model
from test_data import NO_TOOL_ROW, TOOL_ROW
from transformers import LlamaConfig, LlamaForCausalLM
from trl import SFTConfig

from unsloth_demo import config, training
from unsloth_demo.data import to_text

# Replaces the settings that need a GPU. TRL gets all others as `train` sets them.
CPU = {"use_cpu": True, "bf16": False, "fp16": False, "optim": "adamw_torch"}


@pytest.fixture(scope="module")
def model_module():
    """`unsloth_demo.model` with an empty stand-in for Unsloth, which needs Linux."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setitem(sys.modules, "unsloth", SimpleNamespace(FastLanguageModel=None))
        yield importlib.import_module("unsloth_demo.model")


@pytest.fixture(scope="module")
def trainer(tokenizer, tmp_path_factory):
    """The result of one run: three epochs over eight rows."""
    base = LlamaForCausalLM(
        LlamaConfig(
            vocab_size=len(tokenizer),
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=1,
            num_attention_heads=2,
        )
    )
    lora = LoraConfig(
        r=config.LORA_R,
        lora_alpha=config.LORA_ALPHA,
        lora_dropout=config.LORA_DROPOUT,
        target_modules=config.LORA_TARGET_MODULES,
    )
    rows = Dataset.from_list([to_text(row, tokenizer) for row in (TOOL_ROW, NO_TOOL_ROW)] * 4)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(training, "SFTConfig", lambda **settings: SFTConfig(**settings | CPU))
        folder = tmp_path_factory.mktemp("run")
        return training.train(get_peft_model(base, lora), tokenizer, rows, rows, str(folder))


def test_training_changes_the_adapter_and_reports_a_loss_per_epoch(trainer):
    losses = [entry for entry in trainer.state.log_history if "eval_loss" in entry]
    assert len(losses) == config.NUM_EPOCHS
    trained = [w for name, w in trainer.model.named_parameters() if "lora_B" in name]
    assert len(trained) == len(config.LORA_TARGET_MODULES)
    assert all(w.abs().sum() > 0 for w in trained)


def test_each_row_starts_with_one_start_token(trainer, tokenizer):
    for row in trainer.train_dataset["input_ids"]:
        assert row[0] == tokenizer.bos_token_id
        assert row.count(tokenizer.bos_token_id) == 1


def test_warmup_is_a_share_of_the_training_steps(trainer):
    assert trainer.args.get_warmup_steps(1000) == 1000 * config.WARMUP_RATIO


def test_adapter_is_saved_with_the_fixed_template(model_module, trainer, tokenizer, tmp_path):
    model_module.save_lora_adapter(trainer.model, tokenizer, str(tmp_path))
    assert (tmp_path / "adapter_model.safetensors").exists()
    assert (tmp_path / "chat_template.jinja").read_text() == config.CHAT_TEMPLATE_PATH.read_text()


def test_gguf_file_is_moved_to_the_gguf_folder(model_module, tmp_path):
    class FakeModel:
        """Writes two folders, like Unsloth 2026.12."""

        def save_pretrained_gguf(self, folder, tokenizer, quantization_method):
            second = Path(f"{folder}_gguf")
            for path in (Path(folder), second):
                path.mkdir()
            file = second / f"model.{quantization_method.upper()}.gguf"
            file.write_bytes(b"GGUF")
            return {"gguf_files": [str(file)], "gguf_directory": str(second)}

    model_module.save_gguf(FakeModel(), None, str(tmp_path / "run"))
    assert [file.name for file in (tmp_path / "run-gguf").iterdir()] == ["model.Q4_K_M.gguf"]
    assert not (tmp_path / "run-gguf_gguf").exists()


def test_help_works_without_unsloth(monkeypatch, capsys):
    monkeypatch.setitem(sys.modules, "unsloth", None)  # `import unsloth` now fails
    monkeypatch.setattr(sys, "argv", ["finetune", "--help"])
    from unsloth_demo.cli import finetune

    with pytest.raises(SystemExit) as stop:
        finetune.main()
    assert stop.value.code == 0
    assert "--max-samples" in capsys.readouterr().out
