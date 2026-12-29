# Unsloth fine-tuning demo

Fine-tune a 4B model for function calling on one NVIDIA GPU, ask it for a tool call, and export it for vLLM and
llama.cpp.

In function calling, the model answers with the name of a function and its arguments as JSON, and your program runs the
function. This repository trains NVIDIA's
[Llama-3.1-Nemotron-Nano-4B](https://huggingface.co/nvidia/Llama-3.1-Nemotron-Nano-4B-v1.1) for that with
[Unsloth](https://unsloth.ai/docs) and LoRA. It is the example of my
[fine-tuning guide](https://slavadubrov.com/blog/2026/01/04/llm-fine-tuning-guide/), for Python engineers who want to
read and run a complete training.

The training text comes from a chat template. NVIDIA publishes one with the model, and it has an error:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/diagrams/one-missing-brace.dark.svg">
  <img alt="The same tool call, written by two chat templates. NVIDIA's template opens a brace for the call and never closes it, so json.loads stops and the server returns no tool call. The template of this repository adds the brace, and the server returns get_news_headlines for the United States. In the whole training data 0 of 83,660 calls are valid JSON with NVIDIA's template, and all 83,660 with this one." src="docs/diagrams/one-missing-brace.svg" width="840">
</picture>

## See the error without a GPU

You need Git and [uv](https://docs.astral.sh/uv/). `uv sync` downloads 270 MB on a Mac and 3.1 GB on Linux. The script
downloads the model's tokenizer, 17 MB, and with `--all` also the training data, 271 MB.

```bash
git clone https://github.com/slavadubrov/unsloth-finetune-demo.git
cd unsloth-finetune-demo
uv sync
uv run python scripts/check_template.py          # the two calls of the figure
uv run python scripts/check_template.py --all    # all rows, 13 seconds after the download
```

The last command prints:

```text
NVIDIA's template: 0 of 83,660 calls are valid JSON
chat_template.jinja: 83,660 of 83,660 calls are valid JSON
```

## Train the model

You need Linux or WSL2 with an NVIDIA GPU, and about 50 GB of disk space: the model, the merged model and the two steps
of the GGUF export take 9 GB each. The disk space is calculated. Time and GPU memory of a run are not measured.

```bash
# Train on 1,000 random rows, then also save a merged model and a GGUF file.
# Without --max-samples it trains on all 107,170 rows.
uv run finetune --max-samples 1000 --merge --gguf q4_k_m

# Give the adapter one tool, book_flight(destination), and a question.
uv run infer --prompt "Book a flight to Tokyo"
```

The answer should be this call. It shows that the adapter loads and that the format is right:

```text
<TOOLCALL>[{"name": "book_flight", "arguments": {"destination": "Tokyo"}}]</TOOLCALL>
```

## What one run does

1. [`model.py`](src/unsloth_demo/model.py) loads the model in 4-bit and adds a LoRA adapter to all attention and MLP
   layers: rank 16, alpha 32, dropout 0.05. The run trains only the 30 million weights of the adapter.
2. [`data.py`](src/unsloth_demo/data.py) turns each row of
   [glaive-function-calling-v2](https://huggingface.co/datasets/glaiveai/glaive-function-calling-v2) into training text. A
   row has two strings, the function definitions and the conversation.
   [`chat_template.jinja`](src/unsloth_demo/chat_template.jinja) writes both in the format that the server uses later.
   149 of the 112,960 rows are malformed and left out.
3. 5% of the rows are held out. The command prints the first training row, so that you can check the format before the
   training starts.
4. [`training.py`](src/unsloth_demo/training.py) trains for three epochs with TRL: 2 rows per batch, one update for
   every 4 batches, learning rate 2e-4. After each epoch it prints the loss on the held-out rows.
5. The adapter is saved, and then the exports that you asked for. There is no separate command for an export.

The adapter is in `outputs/unsloth-nemotron-function-calling`. The exports add `-merged` or `-gguf` to this name:

| Option | Content of the folder | Use it with |
| --- | --- | --- |
| always | the adapter | `uv run infer`, vLLM |
| `--merge` | the whole model in 16-bit | `uv run infer --model FOLDER`, Transformers 5 |
| `--gguf q4_k_m`, or `q5_k_m`, `q8_0`, `f16` | a GGUF file, and the 16-bit model it was made from | llama.cpp, Ollama |

## Serve the adapter with vLLM

NVIDIA's parser for the tool calls imports a module that exists in vLLM 0.12.0 and not in 0.13.0. Version 0.12.0 has
published vulnerabilities, [one of them critical](https://github.com/advisories/GHSA-4r2x-xpjr-7cvv). Use it only for a
local test, in an environment of its own:

```bash
uv venv --python 3.12 .venv-vllm
uv pip install --python .venv-vllm/bin/python "vllm==0.12.0" "huggingface-hub==0.36.0"
source .venv-vllm/bin/activate

hf download nvidia/Llama-3.1-Nemotron-Nano-4B-v1.1 \
    llama_nemotron_nano_toolcall_parser.py \
    --revision d552708a9d575fa8d4a690b988fd870d65279f98 --local-dir serving

vllm serve nvidia/Llama-3.1-Nemotron-Nano-4B-v1.1 \
    --revision d552708a9d575fa8d4a690b988fd870d65279f98 \
    --enable-lora \
    --lora-modules function-calling=./outputs/unsloth-nemotron-function-calling \
    --enable-auto-tool-choice \
    --tool-parser-plugin ./serving/llama_nemotron_nano_toolcall_parser.py \
    --tool-call-parser llama_nemotron_json \
    --chat-template ./src/unsloth_demo/chat_template.jinja \
    --host 127.0.0.1 \
    --max-model-len 4096
```

In a second terminal, `uv run --with openai infer-vllm` sends the same question and prints the call that the server
found, `book_flight({"destination": "Tokyo"})`.

Do not serve the merged model with this vLLM version. It uses Transformers 4, which reads one position setting of the
merged model wrongly: `rope_theta` becomes 10,000 instead of 3,565,775,107.

## Run the GGUF file

```bash
llama-cli -m outputs/unsloth-nemotron-function-calling-gguf/*.gguf \
    -p "What's the weather in Tokyo?" --ctx-size 4096 --single-turn
```

This tests an answer in plain text. For a tool call, the program must also apply the chat template of the training.

## Change the data, the model or the settings

The settings are in [`config.py`](src/unsloth_demo/config.py).

- **Your own data:** set `DATASET_NAME` and `DATASET_REVISION`, and rewrite `to_messages` in
  [`data.py`](src/unsloth_demo/data.py). It gets one row and returns its messages and its tools in the OpenAI format.
- **Another model:** set `MODEL_NAME` and `MODEL_REVISION`, and replace `chat_template.jinja`, which belongs to this
  model. Then read the training row that `finetune` prints.
- **Less GPU memory:** set `BATCH_SIZE` to 1 and `GRADIENT_ACCUMULATION_STEPS` to 8, or lower `MAX_SEQ_LENGTH`. The
  longest row has 4,076 tokens, so the limit of 4,096 cuts none. 2,048 cuts 265 rows, and 1,024 cuts 8,662.
- **A larger adapter:** raise `LORA_R`, and start vLLM with a higher `--max-lora-rank`. Its default is 16.

## Limits

- **There is no score.** The base model can already write tool calls, so a right answer does not show an improvement. My
  [post-training-lab](https://github.com/slavadubrov/post-training-lab) compares a model before and after the training.
- **Some held-out rows are also in the training rows.** The dataset repeats itself and the split is random: 630 of the
  5,641 held-out rows have an exact copy.
- **The loss counts every token.** 56% of the training tokens belong to the assistant. The model also learns to write the
  definitions, the questions and the function results. The
  [guide](https://slavadubrov.com/blog/2026/01/04/llm-fine-tuning-guide/#practical-demo-fine-tuning-with-unsloth) shows how
  to count only the assistant's tokens.
- **No full training run with the current lock file is recorded.** With it, `finetune --merge` and `infer` ran on a CPU
  with a tiny model of random weights. Training on a GPU, the conversion to GGUF and vLLM were not tested. The guide used
  the versions of commit [`4e678f4`](https://github.com/slavadubrov/unsloth-finetune-demo/blob/4e678f4/uv.lock): Unsloth
  2025.12.10, Transformers 4.57.3 and TRL 0.24.0.

## Development

```bash
make setup    # the locked packages
make check    # Ruff, Pyrefly, Skylos and the tests, without a GPU
```

One test trains a tiny model on the CPU. `make help` lists all targets. Python 3.14 is the default; 3.12 is the oldest
supported version. [MIT license](LICENSE).
