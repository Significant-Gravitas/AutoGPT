---
description: Run AutoGPT's AI blocks on local models with Ollama on a self-hosted AutoGPT. Pull a model, tell AutoGPT's server where Ollama runs, pick the model in a block, and run AutoPilot locally too.
layout:
  description:
    visible: false
---

# Running Ollama with AutoGPT

With [Ollama](https://ollama.com), AutoGPT's AI blocks run on models on your own computer or server. No API key is needed, Ollama runs cost no credits, and your prompts stay on your network.

This works with a self-hosted AutoGPT. The cloud version at platform.agpt.co can't reach Ollama on your computer or home network. To run AutoPilot, the chat assistant, on a local model as well, see [Run AutoPilot on Ollama](#run-autopilot-on-ollama) below.

## Before you start

- A self-hosted AutoGPT: [Setting Up AutoGPT (Self-Host)](getting-started.md), the [release installer](installer.md), or [AutoGPT in one Docker container](single-container.md).
- [Ollama](https://ollama.com/download), installed on the same computer or on another machine on your network.

## 1. Let AutoGPT reach Ollama

If you use Docker Desktop and the Ollama app runs on the same computer, try skipping this step: Docker Desktop usually reaches Ollama without it. Come back to it if a block says "Failed to connect to Ollama."

In every other setup, AutoGPT's containers reach Ollama over the network, so Ollama has to accept connections from the network, not only from its own computer. Choose one way:

- **Ollama app:** open **Settings** and turn on **Expose Ollama to the network**.
  ![Expose Ollama to Network](../content/imgs/ollama/Ollama-Expose-Network.png)
- **Without the app:** set Ollama's environment variable `OLLAMA_HOST=0.0.0.0:11434` and restart Ollama. [Ollama's FAQ](https://docs.ollama.com/faq#how-do-i-configure-ollama-server) shows how on macOS, Linux and Windows.
- **Docker:** the [Ollama image](https://hub.docker.com/r/ollama/ollama) listens on the network already.

  ```bash
  # CPU only
  docker run -d -v ollama:/root/.ollama -p 11434:11434 --name ollama ollama/ollama
  # NVIDIA GPU (needs the NVIDIA Container Toolkit)
  docker run -d --gpus=all -v ollama:/root/.ollama -p 11434:11434 --name ollama ollama/ollama
  # AMD GPU
  docker run -d --device /dev/kfd --device /dev/dri -v ollama:/root/.ollama -p 11434:11434 --name ollama ollama/ollama:rocm
  ```

Ollama has no login, so anyone who can reach that port on your network can use it, and add or delete its models. Keep it off the public internet, and limit port `11434` with a firewall to Docker and the machines you trust. If Ollama runs in Docker on Linux, `ufw` rules [don't cover the port it publishes](https://docs.docker.com/engine/network/packet-filtering-firewalls/#docker-and-ufw).

## 2. Pull a model

AutoGPT's blocks offer five Ollama models: Llama 3.2, Llama 3.3, Llama 3, Llama 3.1 405B and Dolphin Mistral Latest. Pull the one you want with its Ollama name, on the machine that runs Ollama. Llama 3.1 405B is a download of more than 200 GB and needs a large server. Llama 3.2 is small and runs on most computers:

```bash
ollama pull llama3.2
# If Ollama runs in Docker, as in step 1
docker exec ollama ollama pull llama3.2
```

The other names are `llama3.3`, `llama3`, `llama3.1:405b` and `dolphin-mistral:latest`. To use a model that isn't on this list, see [Add another model](#add-another-model).

## 3. Tell AutoGPT where Ollama is

AutoGPT only connects to an Ollama on your own network when its server names the address. Set AutoGPT's `OLLAMA_HOST` to the address its containers use to reach Ollama. This is AutoGPT's own setting, separate from Ollama's variable of the same name in step 1.

| Where Ollama runs | `OLLAMA_HOST` |
| --- | --- |
| The same computer, with Docker Desktop (Windows or macOS) | `host.docker.internal:11434` |
| The same computer, on Linux | Your computer's network address, such as `192.168.0.39:11434` |
| Another machine on your network | That machine's address, such as `192.168.0.50:11434` |

Writing it with `http://` in front works too. Keep the port: without one, AutoGPT trusts every port on that address.

Where to set it depends on how you run AutoGPT:

- **Docker Compose:** in `autogpt_platform/backend/.env`. Then run `docker compose up -d` in `autogpt_platform` to apply it. `docker compose restart` doesn't read the file again.
- **One Docker container:** in the `autogpt.env` file the container runs with. Then recreate the container, as the page for the [release installer](installer.md#runtime-configuration) or for [`docker run`](single-container.md#quick-start) shows.

To find your computer's network address, run `ipconfig` on Windows or `ip addr` on Linux, and use the IPv4 address of your network connection. On macOS, run `ipconfig getifaddr en0`, or look in **System Settings > Network** if that prints nothing.

If you installed from source with [`--with-ollama`](installer.md#running-fully-offline-with-a-local-llm-ollama), `OLLAMA_HOST` is already set. The model that option pulls is for AutoPilot and isn't one the blocks list, so pull one from step 2 as well.

## 4. Use the model in a block

1. In the builder, add an **AI Text Generator** block. The other AI blocks work the same way, apart from [two that can't reach Ollama yet](#what-ollama-models-cant-do).
2. In **LLM Model**, choose **Llama 3.2**. It's listed under **Meta**; Dolphin Mistral Latest is under **Mistral AI**. Look for the exact names from step 2, since the other models in those groups don't run on Ollama.
3. Click **Advanced** on the block and set **Ollama Host** to the same address as `OLLAMA_HOST`, such as `host.docker.internal:11434`. Don't leave it at `localhost:11434`: inside AutoGPT's container, `localhost` is the container itself.
4. Write a prompt, save, and run.

The block has no API key field for Ollama models.

## What Ollama models can't do

- **Tools:** a block that gives the model tools, such as the Orchestrator, stops with "Ollama does not support tools."
- **Files:** a block that sends files with the prompt stops with "Ollama models can't read files sent with the prompt."
- **Long prompts:** AutoGPT counts on 8,192 tokens of context for the Llama models and 32,768 for Dolphin Mistral Latest, but [Ollama's default](https://docs.ollama.com/context-length) is 4,096 on a computer with less than 24 GB of graphics memory. Ollama cuts off what doesn't fit, without an error. It has one limit for all its models, so raise that to the largest number among the models you use. Move the **Context length** slider in the Ollama app's settings, or set `OLLAMA_CONTEXT_LENGTH` the same way as Ollama's `OLLAMA_HOST` in step 1. If Ollama runs in Docker, recreate its container with the setting in the `docker run` command, such as `-e OLLAMA_CONTEXT_LENGTH=32768`. A longer context takes more memory.
- **AI Text Summarizer and AI Condition:** these two blocks always look for Ollama at `localhost:11434`, whatever address you set, so they can't reach it from AutoGPT's container yet. Choose another model for them.

## Run AutoPilot on Ollama

AutoPilot, the chat assistant, is set up separately from the blocks, through `CHAT_USE_LOCAL`, `CHAT_BASE_URL`, `CHAT_API_KEY` and the `CHAT_*_MODEL` settings. See [Running AutoPilot on a self-hosted LLM](copilot-local-llm.md). When you install from source, [`--with-ollama`](installer.md#running-fully-offline-with-a-local-llm-ollama) sets this up for you, with a model chosen for chat.

`CHAT_BASE_URL` also counts as a trusted Ollama address for the blocks, so keep its port too.

## Add another model

Blocks list only the models in AutoGPT's model catalog. To add another Ollama model, change the catalog and rebuild AutoGPT from source. See [Managing LLM Models](contributing/managing-llm-models.md) for every field.

1. Add an entry next to the other Ollama models in `autogpt_platform/backend/backend/data/llm_registry/catalog.py`:

   ```python
   CatalogModel(
       slug="qwen3:8b",  # the model's name, exactly as `ollama list` shows it
       display_name="Qwen3 8B",
       provider="ollama",
       creator="qwen",  # the maker, from the creators list at the top of the file
       context_window=32768,  # set Ollama's context length to at least this
       price_tier=1,
       cost=CatalogModelCost(run_credits=1),
   ),
   ```

2. Add a matching name to the Ollama section of `LLMModel` in `autogpt_platform/backend/backend/data/llm_registry/llm_models.py`:

   ```python
   OLLAMA_QWEN3_8B = "qwen3:8b"
   ```

   AutoGPT refuses to start if a name there has no catalog entry.

3. Rebuild and restart AutoGPT:

   ```bash
   docker compose up -d --build
   ```

   The published single-container image can't pick up a catalog change. Build it from source as described in [Run AutoGPT in One Docker Container](single-container.md#get-an-image).

4. Pull the model where Ollama runs: `ollama pull qwen3:8b`, or `docker exec ollama ollama pull qwen3:8b` for the container.

## Troubleshooting

**"… could not be found, or is on a private network, which is not allowed."**
The block's **Ollama Host** doesn't match `OLLAMA_HOST` on AutoGPT's server: the host name and port must both match. That includes the block's default, `localhost:11434`, once `OLLAMA_HOST` names another address. Set and apply `OLLAMA_HOST` as in step 3, then put the same address in the block.

AI Text Summarizer and AI Condition [give this error even then](#what-ollama-models-cant-do). The backend's log line about it names `TRUST_ENDPOINTS_FOR_REQUESTS`, but that setting doesn't cover Ollama.

**"Failed to connect to Ollama."**
AutoGPT trusts the address but can't reach Ollama there. Check that Ollama is running and accepts connections from the network (step 1), and that the address answers from the machine running AutoGPT:

```bash
curl http://192.168.0.39:11434/api/tags
```

**"model '…' not found (status code: 404)"**
The Ollama that AutoGPT calls doesn't have that model. Pull it there with its exact name, as in step 2, and check that `ollama list` shows it on that machine or in that container.
