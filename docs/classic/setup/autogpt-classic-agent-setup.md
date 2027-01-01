# AutoGPT Classic Agent Setup

[🐋 **Set up & Run with Docker**](docker.md)
&ensp;|&ensp;
[👷🏼 **For Developers**](for-developers.md)

## 📋 Requirements

### Linux / macOS

- uv ([instructions](https://docs.astral.sh/uv/getting-started/installation/)), which also gets a suitable Python (3.12 or 3.13) if you don't have one

### Windows (WSL)

- WSL 2
  - See also the [requirements for Linux](#linux-macos)
- [Docker Desktop](https://docs.docker.com/desktop/setup/install/windows-install/)

### Windows

{% hint style="warning" %}
We recommend setting up AutoGPT with WSL. Some things don't work exactly the same on
Windows and we currently can't provide specialized instructions for all those cases.
{% endhint %}

- uv ([instructions](https://docs.astral.sh/uv/getting-started/installation/)), which also gets a suitable Python (3.12 or 3.13) if you don't have one
- [Docker Desktop](https://docs.docker.com/desktop/setup/install/windows-install/)


## Setting up AutoGPT

### Getting AutoGPT

Since we don't ship AutoGPT as a desktop application, you'll need to download the
[project](https://github.com/Significant-Gravitas/AutoGPT) from GitHub and give it a place on your computer.

![Screenshot of the dialog to clone or download the repo](../.gitbook/assets/get-repo-dialog.png)

- To get the latest bleeding edge version, use `master`.
- If you're looking for more stability, check out the latest AutoGPT [release](https://github.com/Significant-Gravitas/AutoGPT/releases).

{% hint style="info" %}
These instructions don't apply if you're looking to run AutoGPT as a docker image.
Instead, check out the [Docker setup](docker.md) guide.
{% endhint %}

### Completing the Setup

Once you have cloned or downloaded the project, you can find the AutoGPT Agent in the
`classic/original_autogpt/` folder.
Inside this folder you can configure the AutoGPT application with an `.env` file and (optionally) a JSON configuration file:

- `.env` for environment variables, which are mostly used for sensitive data like API keys
- a JSON configuration file to customize certain features of AutoGPT's [Components](../forge/component-agent-introduction/README.md)

See the [Configuration](configuration/options.md) reference for a list of available environment variables.

1. Find the file named `.env.template`. This file may
    be hidden by default in some operating systems due to the dot prefix. To reveal
    hidden files, follow the instructions for your specific operating system:
    [Windows](https://support.microsoft.com/en-us/windows/experience/fileexplorer/file-explorer-in-windows) and [macOS](https://www.pcmag.com/how-to/how-to-access-your-macs-hidden-files).
2. Create a copy of `.env.template` and call it `.env`;
    if you're already in a command prompt/terminal window:
    ```shell
    cp .env.template .env
    ```
3. Open the `.env` file in a text editor.
4. Set API keys for the LLM providers that you want to use: see [below](#setting-up-llm-providers).
5. Enter any other API keys or tokens for services you would like to use.

    {% hint style="info" %}
    To activate and adjust a setting, remove the `# ` prefix.
    {% endhint %}

6. Save and close the `.env` file.
7. _Run `uv sync` in the `classic` folder to install all required dependencies._
8. _Optional: configure the JSON file (e.g. `config.json`) with your desired settings._
    The application will use default settings if you don't provide a JSON configuration file.
    Learn how to [set up the JSON configuration file](../forge/component-agent-introduction/components.md#json-configuration)

You should now be able to explore the CLI (`uv run autogpt --help`) and run the application.

See the [user guide](usage.md) for further instructions.

## Setting up LLM providers

You can use AutoGPT with any of the following LLM providers.
Each of them comes with its own setup instructions.

AutoGPT was originally built on top of OpenAI's GPT-4, but now you can get
similar and interesting results using other models/providers too.
If you don't know which to choose, you can safely go with OpenAI\*.

\* subject to change

### OpenAI

{% hint style="warning" %}
To use AutoGPT with GPT-4 (recommended), you need to set up a paid OpenAI account
with some money in it. Please refer to OpenAI for further instructions.
Free accounts are [limited](https://developers.openai.com/api/docs/guides/rate-limits#usage-tiers) to GPT-3.5 with only 3 requests per minute.
{% endhint %}

1. Make sure you have a paid account with some credits set up: [Settings > Organization > Billing](https://platform.openai.com/account/billing/overview)
2. Get your OpenAI API key from: [API keys](https://platform.openai.com/account/api-keys)
3. Open `.env`
4. Find the line that says `OPENAI_API_KEY=`
5. Insert your OpenAI API Key directly after = without quotes or spaces:
    ```ini
    OPENAI_API_KEY=sk-proj-xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx
    ```

<details>

<summary>Using a GPT Azure-instance</summary>

If you want to use GPT on an Azure instance, set `USE_AZURE` to `True` and
make an Azure configuration file.

Copy `azure.yaml.template` from `classic/original_autogpt/` to `azure.yaml` in the
folder you run AutoGPT in (or the `--workspace` folder, if you set one), and provide
the relevant `azure_endpoint`, `azure_api_version` and deployment IDs for the models
that you want to use. To keep the file somewhere else, set `AZURE_CONFIG_FILE` in
`.env` to its path.

GPT-6 models need `azure_api_version` `2025-03-01-preview` or later, because AutoGPT
calls them through the Responses API.

E.g. if you want to use `gpt-6-luna` and `gpt-6.2-sol`:

```yaml
# Please specify all of these values as double-quoted strings
# Replace string in angled brackets (<>) to your own deployment Name
azure_model_map:
    gpt-6-luna: "<gpt-6-luna-deployment-id>"
    gpt-6.2-sol: "<gpt-6.2-sol-deployment-id>"
    ...
```

Details can be found in the [openai/python-sdk/azure](https://github.com/openai/openai-python?tab=readme-ov-file#microsoft-azure-openai), and in the Azure OpenAI docs for the embedding model.
If you're on Windows you may need to install an [MSVC library](https://learn.microsoft.com/en-us/cpp/windows/latest-supported-vc-redist?view=msvc-170).

</details>

{% hint style="warning" %}
Keep an eye on your API costs on [the Usage page](https://platform.openai.com/account/usage).
{% endhint %}


### Anthropic

1. Make sure you have credits in your account: [Settings > Plans & billing](https://platform.claude.com/spending/billing)
2. Get your Anthropic API key from [Settings > API keys](https://platform.claude.com/keys/api-keys)
3. Open `.env`
4. Find the line that says `ANTHROPIC_API_KEY=`
5. Insert your Anthropic API Key directly after = without quotes or spaces:
    ```ini
    ANTHROPIC_API_KEY=sk-ant-api03-xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx
    ```
6. If this is your only API key, AutoGPT uses Claude Sonnet 5.6 and Claude Haiku 5.5.
   To use other models, or if you have also set `OPENAI_API_KEY`, set `SMART_LLM` and
   `FAST_LLM` to the Claude models you want to use.
   See Anthropic's [models overview](https://platform.claude.com/docs/en/models/overview) for info on the available models.
   Example:
    ```ini
    SMART_LLM=claude-sonnet-5-6
    FAST_LLM=claude-haiku-5-5
    ```

{% hint style="warning" %}
Keep an eye on your API costs on [the Usage page](https://platform.claude.com/spending/api-usage).
{% endhint %}


### Groq

{% hint style="info" %}
Although Groq is supported, its built-in function calling API isn't mature.
Any features using this API may experience degraded performance.
Let us know your experience!
{% endhint %}

1. Get your Groq API key from [Settings > API keys](https://console.groq.com/keys)
2. Open `.env`
3. Find the line that says `GROQ_API_KEY=`
4. Insert your Groq API Key directly after = without quotes or spaces:
    ```ini
    GROQ_API_KEY=gsk_xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx
    ```
5. If this is your only API key, AutoGPT uses the two models below. If you have also set
   a key for another provider, set `SMART_LLM` and `FAST_LLM` to the Groq models you want
   to use:
    ```ini
    SMART_LLM=openai/gpt-oss-120b
    FAST_LLM=openai/gpt-oss-20b
    ```
   AutoGPT supports these two of [Groq's models](https://console.groq.com/docs/models).


### Llamafile

With llamafile you can run models locally, which means no need to set up billing.

For more information and in-depth documentation, check out the [llamafile documentation](https://github.com/mozilla-ai/llamafile#readme).

{% hint style="warning" %}
If AutoGPT can't reach the llamafile server when it starts, it replaces the llamafile
model with `gpt-6-luna`. If `OPENAI_API_KEY` is set, your prompts then go to OpenAI.
{% endhint %}

{% hint style="warning" %}
At the moment, llamafile only serves one model at a time. This means you can not
set `SMART_LLM` and `FAST_LLM` to two different llamafile models.
{% endhint %}

{% hint style="warning" %}
Due to the issues linked below, llamafiles don't work on WSL. To use a llamafile
with AutoGPT in WSL, you will have to run the llamafile in Windows (outside WSL).

* [mozilla-ai/llamafile#356](https://github.com/mozilla-ai/llamafile/issues/356)
* [mozilla-ai/llamafile#100](https://github.com/mozilla-ai/llamafile/issues/100)
{% endhint %}

<details>

<summary>Instructions</summary>

1. Get the `llamafile/serve.py` script through one of these two ways:
    1. Clone the AutoGPT repo somewhere in your Windows environment,
       with the script located at `classic/original_autogpt/scripts/llamafile/serve.py`
    2. Download just the [serve.py](https://github.com/Significant-Gravitas/AutoGPT/blob/master/classic/original_autogpt/scripts/llamafile/serve.py) script somewhere in your Windows environment
2. Make sure you have `click` installed: `pip install click`
3. Run `ip route | grep default | awk '{print $3}'` *inside WSL* to get the address
   of the WSL host machine
4. Run `python3 serve.py --host {WSL_HOST_ADDR}`, where `{WSL_HOST_ADDR}`
   is the address you found at step 3.
   If port 8080 is taken, also specify a different port using `--port {PORT}`.
5. In WSL, set `LLAMAFILE_API_BASE=http://{WSL_HOST_ADDR}:8080/v1` in your `.env`.
6. Follow the rest of the regular instructions below.

</details>

{% hint style="info" %}
These instructions will download and use `mistral-7b-instruct-v0.2.Q5_K_M.llamafile`.
`mistral-7b-instruct-v0.2` is currently the only tested and supported model.
If you want to try other models, you'll have to add them to `LlamafileModelName` in
[`llamafile.py`](https://github.com/Significant-Gravitas/AutoGPT/blob/master/classic/forge/forge/llm/providers/llamafile/llamafile.py).
For optimal results, you may also have to add some logic to adapt the message format,
like `LlamafileProvider._adapt_chat_messages_for_mistral_instruct(..)` does.
{% endhint %}

1. Run the llamafile serve script:
   ```shell
   python3 ./scripts/llamafile/serve.py
   ```
   The first time this is run, it will download a file containing the model + runtime,
   which may take a while and a few gigabytes of disk space.

   To force GPU acceleration, add `--force-gpu` to the command.

2. In `.env`, set both `SMART_LLM` and `FAST_LLM` to `mistral-7b-instruct-v0.2`.
   If you leave one of them unset, it uses its OpenAI default, which needs `OPENAI_API_KEY`.

3. If the server is running on different address than `http://localhost:8080/v1`,
   set `LLAMAFILE_API_BASE` in `.env` to the right base URL
