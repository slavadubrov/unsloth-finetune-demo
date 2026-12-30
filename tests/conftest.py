import pytest
from transformers import AutoTokenizer

from unsloth_demo.config import CHAT_TEMPLATE_PATH, MODEL_NAME, MODEL_REVISION


@pytest.fixture(scope="session")
def published_tokenizer():
    """The model's tokenizer with NVIDIA's own chat template. The first run downloads 17 MB."""
    return AutoTokenizer.from_pretrained(MODEL_NAME, revision=MODEL_REVISION)


@pytest.fixture(scope="session")
def tokenizer():
    """The same tokenizer with chat_template.jinja, as in `load_model_and_tokenizer`."""
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, revision=MODEL_REVISION)
    tokenizer.chat_template = CHAT_TEMPLATE_PATH.read_text()
    return tokenizer
