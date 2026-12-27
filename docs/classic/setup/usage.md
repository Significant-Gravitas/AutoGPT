# AutoGPT Agent User Guide

{% hint style="info" %}
This guide assumes you are in the `classic` folder, where the AutoGPT Classic project
is located.
{% endhint %}

## Command Line Interface

Running `poetry run autogpt` (or any of its subcommands) with `--help` lists all the possible
sub-commands and arguments you can use:

```shell
$ poetry run autogpt --help
Usage: autogpt [OPTIONS] COMMAND [ARGS]...

Options:
  --help  Show this message and exit.

Commands:
  acp     Runs AutoGPT inside a code editor or another program that...
  config  Interactive settings configuration browser.
  run     Sets up and runs an agent, based on the task specified by the...
```

{% hint style="info" %}
**For Windows users**

On Windows, you can also use `.\autogpt.bat` in the `original_autogpt` folder instead of `poetry run autogpt`.
Everything else (subcommands, arguments) should work the same.
{% endhint %}

{% hint style="info" %}
**Usage with Docker**

For use with Docker, run the examples in the folder with your `docker-compose.yml`
(`classic/original_autogpt` in a clone of the repository), and replace `poetry run autogpt`
with `docker compose run --rm auto-gpt`:

* `docker compose run --rm auto-gpt run --continuous`

`--rm` removes the container when AutoGPT stops. To resume agents later, `docker-compose.yml`
has to mount the workspace's `.autogpt` folder (`/app/.autogpt` by default), as described in
[Set up with Docker](docker.md#running-autogpt-with-docker).
{% endhint %}

### `run` &ndash; CLI mode

The `run` sub-command starts AutoGPT with the legacy CLI interface.

<details>

<summary><code>poetry run autogpt run --help</code></summary>

```shell
$ poetry run autogpt run --help
Usage: autogpt run [OPTIONS]

  Sets up and runs an agent, based on the task specified by the user, or resumes
  an existing agent.

Options:
  -c, --continuous                Enable Continuous Mode
  -l, --continuous-limit INTEGER  Defines the number of times to run in
                                  continuous mode
  --speak                         Enable Speak Mode
  --install-plugin-deps           Installs external dependencies for 3rd party
                                  plugins.
  --skip-news                     Specifies whether to suppress the output of
                                  latest news on startup.
  -y, --skip-reprompt             Skips the re-prompting messages at the
                                  beginning of the script
  --ai-name TEXT                  AI name override
  --ai-role TEXT                  AI role override
  --constraint TEXT               Add or override AI constraints to include in
                                  the prompt; may be used multiple times to pass
                                  multiple constraints
  --resource TEXT                 Add or override AI resources to include in the
                                  prompt; may be used multiple times to pass
                                  multiple resources
  --best-practice TEXT            Add or override AI best practices to include
                                  in the prompt; may be used multiple times to
                                  pass multiple best practices
  --override-directives           If specified, --constraint, --resource and
                                  --best-practice will override the AI's
                                  directives instead of being appended to them
  --debug                         Implies --log-level=DEBUG --log-format=debug
  --log-level [CRITICAL|FATAL|ERROR|WARN|WARNING|INFO|DEBUG|NOTSET]
  --log-format [simple|debug|structured_google_cloud]
                                  Choose a log format; defaults to 'simple'.
                                  Also implies --log-file-format, unless it is
                                  specified explicitly. Using the
                                  'structured_google_cloud' format disables log
                                  file output.
  --log-file-format [simple|debug|structured_google_cloud]
                                  Override the format used for the log file
                                  output. Defaults to the application's global
                                  --log-format.
  --component-config-file FILE    Path to a json configuration file
  -w, --workspace DIRECTORY       Workspace directory for AutoGPT to operate in.
                                  Defaults to current directory. Agent data will
                                  be stored in .autogpt/ subdirectory.
  --help                          Show this message and exit.
```

</details>

This mode allows running a single agent, and saves the agent's state when terminated.
This means you can *resume* agents at a later time. See also [agent state](#agent-state).

{% hint style="info" %}
For legacy reasons, the CLI will default to the `run` subcommand when none is
specified: running `poetry run autogpt` does the same as `poetry run autogpt run`,
but this may change in the future.
{% endhint %}

#### 💀 Continuous Mode ⚠️

Run the AI without a cycle limit, or set one with `--continuous-limit`.
AutoGPT still asks you to authorize each command that the agent's permission settings don't already allow.
Continuous mode is NOT recommended.
It is potentially dangerous and may cause your AI to run forever.
Use at your own risk.

```shell
poetry run autogpt run --continuous
```

To exit the program, press Ctrl+C

### `acp` &ndash; in your code editor

With `acp`, AutoGPT works inside another program, like [T3 Code](https://t3.codes) or the code editor [Zed](https://zed.dev). You give it tasks there,
see each command, and approve what the
[permission settings](https://github.com/Significant-Gravitas/AutoGPT/blob/master/classic/README.md#permissions) don't
already allow. When it writes a file, you usually see a diff, but not if a shell command changes one. This works with every program that supports the
[Agent Client Protocol](https://agentclientprotocol.com/get-started/clients) (ACP).

**1. Install AutoGPT.** With [uv](https://docs.astral.sh/uv/getting-started/installation/), this takes one command. You don't
need Poetry or a copy of the repository:

```shell
uv tool install --python 3.12 "git+https://github.com/Significant-Gravitas/AutoGPT#subdirectory=classic"
```

`uv tool upgrade autogpt-classic` updates it later.

**2. Tell your program how to start it.** In T3 Code, open **Settings > Providers**, add a provider, and choose
**Local ACP command**. The executable is `autogpt`, and the only argument is `acp`. In Zed, add this to `settings.json`:

```json
{
  "agent_servers": {
    "AutoGPT": {
      "type": "custom",
      "command": "autogpt",
      "args": ["acp"],
      "env": {}
    }
  }
}
```

If your program can't find `autogpt`, use the full path. `uv tool dir --bin` shows the folder that it is in.

To run your own copy of the repository instead, use `poetry` as the command, with the arguments `-P`,
`/path/to/AutoGPT/classic`, `run`, `autogpt` and `acp`.

**3. Set your API key** in `~/.autogpt/.env`, or in the environment variables that your program gives AutoGPT (`env`
above). If a setting is in both, your program's counts. AutoGPT doesn't read a `.env` file in the folder that you open,
unless that is AutoGPT's own.

A few things to know:

* **Model, reasoning effort and prompt strategy** can be chosen for each conversation, if your program shows such options.
  [The settings](https://github.com/Significant-Gravitas/AutoGPT/blob/master/classic/original_autogpt/.env.template) say what
  they are at the start.
* **Files:** AutoGPT works in the folder that you have opened. Skills in its `.autogpt/skills` folder are available, like
  with `autogpt run`.
* **Permissions and conversations** are kept in `~/.autogpt/acp`, for each folder. They are not in the folder itself, so
  a project that you have cloned from somebody else can't allow AutoGPT anything. What you allow in `autogpt run` doesn't
  count here, but what `.autogpt/autogpt.yaml` in the folder denies stays denied.
* **Earlier conversations** can be opened again if your program supports that.
* **Stopping** takes effect right away while AutoGPT waits for the model or for you. A shell command that is already
  running gets to its end first.
* **MCP servers** that are set up in your program are not available to AutoGPT.

To use AutoGPT from a program of your own, start `autogpt acp` with one of the
[SDKs for ACP](https://agentclientprotocol.com/libraries/python). It uses stdin and stdout, and logs to stderr.

<details>

<summary><code>poetry run autogpt acp --help</code></summary>

```shell
$ poetry run autogpt acp --help
Usage: autogpt acp [OPTIONS]

  Runs AutoGPT inside a code editor or another program that supports the Agent
  Client Protocol (ACP). That program starts this command itself.

Options:
  --debug                         Implies --log-level=DEBUG --log-format=debug
  --log-level [CRITICAL|FATAL|ERROR|WARN|WARNING|INFO|DEBUG|NOTSET]
  --log-format [simple|debug|structured_google_cloud]
                                  Choose a log format; defaults to 'simple'.
                                  Also implies --log-file-format, unless it is
                                  specified explicitly. Using the
                                  'structured_google_cloud' format disables
                                  log file output.
  --log-file-format [simple|debug|structured_google_cloud]
                                  Override the format used for the log file
                                  output. Defaults to the application's global
                                  --log-format.
  --help                          Show this message and exit.
```

</details>

### Arguments

{% hint style="warning" %}
Most arguments are equivalent to configuration options. See [`.env.template`](https://github.com/Significant-Gravitas/AutoGPT/blob/master/classic/original_autogpt/.env.template)
for all available configuration options.
{% endhint %}

{% hint style="info" %}
Replace anything in angled brackets (<>) to a value you want to specify
{% endhint %}

Here are some common arguments you can use when running AutoGPT:

* Run AutoGPT in a different workspace directory

    ```shell
    poetry run autogpt run --workspace <directory>
    ```

* Run AutoGPT with a component configuration file

    ```shell
    poetry run autogpt run --component-config-file <filename>
    ```

{% hint style="info" %}
There are shorthands for some of these flags, for example `-w` for `--workspace`.
Use `poetry run autogpt run --help` for more information.
{% endhint %}

## Agent State

The state of individual agents is stored in the `.autogpt/agents` folder of the workspace. You can use this
in various ways:

* Resume your agent at a later time.
* Create "checkpoints" for your agent so you can always go back to specific points in
    its history.
* Share your agent!

## Workspace

Agents can read and write files. This happens in the workspace: the folder you run AutoGPT in,
or the one you set with `--workspace`. With `acp`, it is the folder you have opened in the other program.
The file commands can't access files outside this folder *unless* `RESTRICT_TO_WORKSPACE` is set to `False`.

This limit doesn't cover code or shell commands that the agent runs. When AutoGPT runs in Docker,
`execute_python_code` and `execute_python_file` run the code in AutoGPT's own container, where it
can read and change any file and see the environment variables, including your API keys.
Otherwise the code runs in a separate container that mounts only the workspace.

{% hint style="warning" %}
We do not recommend disabling `RESTRICT_TO_WORKSPACE`, unless AutoGPT is running in
a sandbox environment where it couldn't do any damage (e.g. Docker or a VM).
{% endhint %}

## Logs

Activity, Error, and Debug logs are located in `classic/forge/logs`.

{% hint style="success" %}
Do you notice weird behavior with your agent? Do you have an interesting use case? Do you have a bug you want to report?
Follow the step below to enable your logs. You can include these logs when making an issue report or discussing an issue with us.
{% endhint %}

To print out debug logs:

```shell
poetry run autogpt run --debug
```

## Disabling Commands

The best way to disable commands is to disable or remove the [component](../forge/component-agent-introduction/components.md) that provides them.
However, if you want to selectively disable some commands, you can use the `DISABLED_COMMANDS` config in your `.env`.
Put the names of the commands you want to disable, separated by commas.
You can find the list of commands in built-in components [here](../forge/component-agent-introduction/built-in-components.md).

For example, to disable python coding features, set it to the value below:

```ini
DISABLED_COMMANDS=execute_python_code,execute_python_file
```
