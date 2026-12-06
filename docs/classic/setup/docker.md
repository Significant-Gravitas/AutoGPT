# Set up with Docker

{% hint style="warning" %}
Docker Compose version 1.29.0 or later is required to use version 3.9 of the Compose file format.
You can check the version of Docker Compose installed on your system by running the following command: `docker compose version`

This will display the version of Docker Compose that is currently installed on your system.

If you need to upgrade Docker Compose to a newer version, you can follow the installation instructions in the Docker documentation: https://docs.docker.com/compose/install/
{% endhint %}

## Basic Setup

1. Make sure you have Docker installed, see [requirements](autogpt-classic-agent-setup.md#requirements)
2. Create a project directory for AutoGPT

    ```shell
    mkdir AutoGPT
    cd AutoGPT
    ```

3. In the project directory, create a file called `docker-compose.yml`:

<details>

<summary><code>docker-compose.yml</code> for &lt;= v0.4.7</summary>

```yaml
version: "3.9"
services:
  auto-gpt:
    image: significantgravitas/auto-gpt
    env_file:
      - .env
    profiles: ["exclude-from-up"]
    volumes:
      - ./auto_gpt_workspace:/app/auto_gpt_workspace
      - ./data:/app/data
      ## allow auto-gpt to write logs to disk
      - ./logs:/app/logs
      ## uncomment following lines if you want to make use of these files
      ## you must have them existing in the same folder as this docker-compose.yml
      #- type: bind
      #  source: ./azure.yaml
      #  target: /app/azure.yaml
```

</details>

<details>

<summary><code>docker-compose.yml</code> for &gt; v0.4.7 (including <code>master</code>)</summary>

```yaml
version: "3.9"
services:
  auto-gpt:
    image: significantgravitas/auto-gpt:latest-dev
    env_file:
      - .env
    ports:
      ## the API has no authentication, so publish it on localhost only
      ## (Docker Engine 28.0+; older versions let machines on your local network reach it)
      - "127.0.0.1:8000:8000"  # remove this if you just want to run a single agent in TTY mode
    profiles: ["exclude-from-up"]
    volumes:
      ## keep agent state between runs
      - ./.autogpt:/app/.autogpt
      - ./data:/app/data
      ## allow auto-gpt to write logs to disk
      - ./logs:/app/forge/logs
      ## uncomment following lines if you want to make use of these files
      ## you must have them existing in the same folder as this docker-compose.yml
      ## component configuration file
      #- type: bind
      #  source: ./config.json
      #  target: /app/config.json
```

</details>

4. Download [`.env.template`](https://github.com/Significant-Gravitas/AutoGPT/blob/master/classic/original_autogpt/.env.template) and save it as `.env` in the AutoGPT folder.
5. Follow the standard [configuration instructions](autogpt-classic-agent-setup.md#completing-the-setup),
   from step 3 onwards and excluding `poetry install` steps.
6. Pull the image from [Docker Hub](https://hub.docker.com/r/significantgravitas/auto-gpt).
   The `latest-dev` tag is built from `master`, the code these pages describe. The `latest` tag
   is v0.5.1 from April 2024, which lacks newer options such as `--workspace`.

    ```shell
    docker pull significantgravitas/auto-gpt:latest-dev
    ```
7. _Optional: mount configuration file._
      If you have a component configuration file, for example `config.json`, place it next to `docker-compose.yml`, uncomment the lines in `docker-compose.yml` that mount it, and set `COMPONENT_CONFIG_FILE=/app/config.json` in `.env`.
      Component configuration files aren't supported in v0.4.7 and earlier.
      To learn more about configuring, see [Component configuration](../forge/component-agent-introduction/components.md#json-configuration)

{% hint style="info" %}
**Docker only supports headless browsing**

AutoGPT uses a browser in headless mode by default: `"headless": true` in the `WebPlaywrightConfiguration` of the [component configuration](../forge/component-agent-introduction/built-in-components.md#webplaywrightcomponent).
Please do not change this setting in combination with Docker, or AutoGPT will crash.
{% endhint %}

## Developer Setup

{% hint style="success" %}
Use this setup if you have cloned the repository and have made (or want to make)
changes to the codebase.
{% endhint %}

1. In `classic/original_autogpt`, copy `.env.template` to `.env`.
2. Follow the standard [configuration instructions](autogpt-classic-agent-setup.md#completing-the-setup),
   from step 3 onwards and excluding `poetry install` steps.
3. To keep agent state between runs, add `- ./.autogpt:/app/.autogpt` under `volumes`
   in `docker-compose.yml`.
4. The API has no authentication, so publish it on localhost only: in `docker-compose.yml`,
   change `"8000:8000"` under `ports` to `"127.0.0.1:8000:8000"`. This needs Docker Engine 28.0 or
   later; older versions let machines on your local network reach ports published on localhost.

## Running AutoGPT with Docker

After following setup instructions above, you can run AutoGPT with the following command:

```shell
docker compose run --rm auto-gpt
```

This creates and starts an AutoGPT container, and removes it after the application stops.
This does not mean your agents will be lost: their state is stored in `/app/.autogpt`, which
`docker-compose.yml` mounts. In `run` mode, the files the agent writes go to `/app`, which
isn't mounted. To keep them, set a mounted folder as the workspace, e.g. `run --workspace /app/data`
with the Basic Setup. Agent state is then stored in `/app/data/.autogpt`, so resume each agent
with the workspace it was saved in. AutoGPT also looks for `azure.yaml` in the workspace. If you
use Azure, set `AZURE_CONFIG_FILE` in `.env` to the file's path inside the container, which works
with or without `--workspace`:

* Basic Setup: put `azure.yaml` in `data` and set `AZURE_CONFIG_FILE=/app/data/azure.yaml`.
* Developer Setup: put it in `classic/original_autogpt`, which `docker-compose.yml` mounts at
  `/app/classic/original_autogpt`, and set `AZURE_CONFIG_FILE=/app/classic/original_autogpt/azure.yaml`.

Subcommands and arguments work the same as described in the [user guide](usage.md#command-line-interface):

* Run AutoGPT:
    ```shell
    docker compose run --rm --service-ports auto-gpt serve
    ```
* Run AutoGPT in TTY mode, with continuous mode.
    ```shell
    docker compose run --rm auto-gpt run --continuous
    ```

If you dare, you can also build and run it with "vanilla" docker commands, in the `classic` folder:

```shell
docker build -t autogpt -f Dockerfile.autogpt .
docker run -it --env-file=original_autogpt/.env -v $PWD:/app autogpt
docker run -it --env-file=original_autogpt/.env -v $PWD:/app --rm autogpt run --continuous
```
