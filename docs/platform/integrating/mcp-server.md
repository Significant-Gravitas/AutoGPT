---
description: >-
  Connect Claude Code, Codex, Cursor, VS Code, Claude Desktop or any MCP client
  to AutoGPT, so an AI assistant can find, build and run your agents.
icon: plug
---

# MCP server

AutoGPT runs a [Model Context Protocol](https://modelcontextprotocol.io) server alongside the API. Connect an AI assistant to it and the assistant can search the marketplace and your library, build and edit agents, run them, read their results, and manage folders, schedules and files, all within the permissions of the key you give it.

| Where AutoGPT runs | MCP server URL |
| --- | --- |
| AutoGPT Cloud | `https://mcp.agpt.co/mcp` |
| Self-hosted with Docker Compose | `http://localhost:8006/api/v2/mcp/` |
| Self-hosted single container | `http://localhost:3000/_agpt/api/v2/mcp/` |

On a self-hosted instance it is `$AUTOGPT_API_URL/mcp/`. AutoGPT Cloud also still answers at its earlier address, `https://backend.agpt.co/api/v2/mcp/`, so a client set up with it keeps working.

* **Transport:** Streamable HTTP. Tool calls don't depend on each other: you pass the IDs from one result into the next call.
* **Protocol:** MCP revision 2026-07-28, where a client asks once with `server/discover` and needs no handshake. Clients that start with the older `initialize` handshake (revisions up to 2025-11-25) work too.
* **Authentication:** an [API key](authentication.md#create-an-api-key) sent as `Authorization: Bearer agpt_...`. OAuth access tokens work too, and a client can [sign in with OAuth](#sign-in-with-oauth) itself.
* **Tools:** the server only lists the tools the key's permissions allow. Give the key exactly the powers you want the assistant to have.

{% hint style="info" %}
This server acts on your AutoGPT account. To let an assistant **read these docs** instead, use the docs server at `https://agpt.co/docs/~gitbook/mcp`. See [Build with AI coding agents](ai-coding-agents.md).
{% endhint %}

## Connect a client

Create an API key for the assistant first. For a coding assistant that should be able to do everything, tick **Identity, Read Library, Write Library, Read Graph, Write Graph, Read Block, Run Agent, Read Run, Share Run, Read Files, Write Files, Read Schedule, Write Schedule, Read Credits**. Then set `AUTOGPT_API_URL` and `AUTOGPT_API_KEY` in the environment the client starts from.

On AutoGPT Cloud, an example that builds the address from `$AUTOGPT_API_URL` reaches the server at its earlier address, which still works. You can write `https://mcp.agpt.co/mcp` in its place.

{% tabs %}
{% tab title="Claude Code" %}
Add the server to a project in `.mcp.json`. Claude Code expands `${VAR}` from the environment, so the key stays out of the file:

{% code title=".mcp.json" %}
```json
{
  "mcpServers": {
    "autogpt": {
      "type": "http",
      "url": "${AUTOGPT_API_URL}/mcp/",
      "headers": {
        "Authorization": "Bearer ${AUTOGPT_API_KEY}"
      }
    }
  }
}
```
{% endcode %}

Or add it for your user from the command line. This stores the key in Claude Code's configuration:

```bash
claude mcp add --transport http --scope user autogpt "$AUTOGPT_API_URL/mcp/" \
  --header "Authorization: Bearer $AUTOGPT_API_KEY"
```

Check it with `claude mcp list`.
{% endtab %}

{% tab title="Codex" %}
Add the server to `~/.codex/config.toml`. Codex reads the key from the environment variable you name:

{% code title="~/.codex/config.toml" %}
```toml
[mcp_servers.autogpt]
url = "https://mcp.agpt.co/mcp"
bearer_token_env_var = "AUTOGPT_API_KEY"
```
{% endcode %}

For a self-hosted instance, change `url` to your instance's MCP server URL.
{% endtab %}

{% tab title="Cursor" %}
Add the server to `.cursor/mcp.json` in your project, or `~/.cursor/mcp.json` for every project:

{% code title=".cursor/mcp.json" %}
```json
{
  "mcpServers": {
    "autogpt": {
      "url": "https://mcp.agpt.co/mcp",
      "headers": {
        "Authorization": "Bearer ${env:AUTOGPT_API_KEY}"
      }
    }
  }
}
```
{% endcode %}
{% endtab %}

{% tab title="VS Code" %}
Add the server to `.vscode/mcp.json`. VS Code asks for the key the first time and stores it securely:

{% code title=".vscode/mcp.json" %}
```json
{
  "servers": {
    "autogpt": {
      "type": "http",
      "url": "https://mcp.agpt.co/mcp",
      "headers": {
        "Authorization": "Bearer ${input:autogpt-api-key}"
      }
    }
  },
  "inputs": [
    {
      "type": "promptString",
      "id": "autogpt-api-key",
      "description": "AutoGPT API key",
      "password": true
    }
  ]
}
```
{% endcode %}
{% endtab %}

{% tab title="Claude Desktop" %}
Claude Desktop starts local servers, so bridge to the remote one with [`mcp-remote`](https://www.npmjs.com/package/mcp-remote) (needs Node.js). In **Settings → Developer → Edit Config**:

{% code title="claude_desktop_config.json" %}
```json
{
  "mcpServers": {
    "autogpt": {
      "command": "npx",
      "args": [
        "-y",
        "mcp-remote",
        "https://mcp.agpt.co/mcp",
        "--header",
        "Authorization:${AUTOGPT_AUTH_HEADER}"
      ],
      "env": {
        "AUTOGPT_AUTH_HEADER": "Bearer agpt_..."
      }
    }
  }
}
```
{% endcode %}

Restart Claude Desktop after saving.
{% endtab %}

{% tab title="Python" %}
With the official [MCP Python SDK](https://pypi.org/project/mcp/) (`pip install mcp`; tested with 2.3):

```python
import asyncio
import os

import httpx2
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client

URL = os.environ["AUTOGPT_API_URL"].rstrip("/") + "/mcp/"
HEADERS = {"Authorization": f"Bearer {os.environ['AUTOGPT_API_KEY']}"}


async def main():
    async with httpx2.AsyncClient(headers=HEADERS, timeout=60) as http:
        async with streamable_http_client(URL, http_client=http) as (read, write, *_):
            async with ClientSession(read, write) as session:
                await session.initialize()
                tools = await session.list_tools()
                print([tool.name for tool in tools.tools])


asyncio.run(main())
```

On version 1 of the SDK, import `httpx` instead of `httpx2`. [Call the tools from code](#call-the-tools-from-code) carries on from here.
{% endtab %}
{% endtabs %}

Any other client that supports Streamable HTTP works the same way: point it at the URL and send the `Authorization` header.

## Sign in with OAuth

A client that supports MCP's OAuth sign-in can connect without an API key. It finds AutoGPT's consent page and token endpoint from the server itself, opens the consent page in your browser, and keeps the tokens it gets. Claude, ChatGPT and Claude Code identify themselves with a Client ID Metadata Document, and other clients can register themselves, so they need only the server's URL. With Claude Code:

```bash
claude mcp add --transport http --scope user autogpt "$AUTOGPT_API_URL/mcp/"
```

Then run `/mcp` in Claude Code and pick the server to sign in.

A client that identifies itself with a Client ID Metadata Document uses an https URL as its client ID, and AutoGPT reads the client's name and redirect URIs from the document there, accepting no other redirect. The consent page shows the URL's host, marked Verified for the hosts in `OAUTH_VERIFIED_CLIENT_HOSTS` (claude.ai and chatgpt.com unless you change it) and the exact documents in `OAUTH_VERIFIED_CLIENT_IDS` (Google Antigravity's and Muse's unless you change it). Such a client is public, must use PKCE and gets only the permissions the [tools](#tools) need, like one that registered itself. A self-hosted instance can turn this off with `OAUTH_CLIENT_ID_METADATA_DOCUMENTS=false`; such clients then can't sign in.

A client that registers itself has no secret and must use PKCE. It can send the user back to an `https` site other than the instance's own, to `http` on `localhost`, `127.0.0.1` or `[::1]` on any port, or to a desktop app's own link, such as Cursor's `cursor://`. It can ask only for the permissions the [tools](#tools) need, and gets all of them if it names none. A name is only a claim, so the consent page tells the user AutoGPT hasn't reviewed the app and where it will send them. The exception is a client that sends users only to one verified client's callbacks, listed exactly in `OAUTH_VERIFIED_CALLBACK_CLIENTS` (by default Google Antigravity's Remote Agents): its codes reach nobody else, so the consent page shows it under that client's name, marked Verified. A name that claims Claude, Anthropic, ChatGPT, OpenAI, Antigravity, AutoGPT or Otto, even spelled with lookalike letters from other alphabets, is refused if it sends users to a website that isn't that name's own, and a name claiming two brands needs both to own it. AutoGPT and Otto own no website: beside a brand they read as this server's name, as in "Claude (autogpt)", and on their own they're refused for any website. To cut off an abusive client, list its host, or its desktop app's link scheme, in `OAUTH_BLOCKED_CLIENT_HOSTS`. A self-hosted instance can turn self-registration off with `OAUTH_DYNAMIC_CLIENT_REGISTRATION=false` for the backend; clients that registered themselves then can't sign in.

A client that does neither needs the client ID and secret of a [registered OAuth application](oauth-guide.md#prerequisites). Register the application with:

* the redirect URI the client listens on. Claude Code uses `http://localhost:<port>/callback`, with the port you give it as `--callback-port`.
* every permission the server's tools need: Read Credits, Read Files, Read Library, Read Run, Read Schedule, Run Agent, Share Run, Write Files, Write Graph, Write Library and Write Schedule. A client asks for all of them, and the consent page refuses an application that isn't allowed one.

When an update gives the tools a new permission, as Share Run came with `share_run` and `unshare_run`, an application registered before it can't sign in until an admin allows it that permission under Admin › OAuth Apps. A client that registered itself with every permission the tools needed until then is updated with the release; one that registered with fewer keeps them, and registers again to get the new permission. A client that uses a metadata document is updated with the release too, or at the latest when its document is next fetched, within a day.

To use one with Claude Code:

```bash
claude mcp add --transport http --scope user autogpt "$AUTOGPT_API_URL/mcp/" \
  --client-id "$AUTOGPT_CLIENT_ID" --client-secret --callback-port 8765
```

It asks for the client secret. Then run `/mcp` in Claude Code and pick the server to sign in.

## Tools

| Tool | What it does | Permissions it needs |
| --- | --- | --- |
| `find_agent` | Search the public marketplace. | none |
| `find_library_agent` | Search your library, or look an agent up by ID. | Read Library |
| `run_agent` | Run or schedule a library agent, after checking its inputs and credentials. | Run Agent |
| `view_agent_output` | Read the outputs of an agent's runs. | Read Run |
| `share_run`, `unshare_run` | Share a run on a public page, or stop sharing it. `share_run` returns `{"type": "run_share", "shared": true, "share_url": "..."}`: anyone with that link sees the workflow's name and description, the run's status and start time, and its outputs and output files, without signing in. Sharing a run again gives it a new link, and the old one stops working. After `unshare_run`, the link answers not found. Like the REST API's `POST` and `DELETE /runs/{run_id}/share`, both take the run's ID as `run_id`, the `execution_id` that `run_agent` returns, and need Read Run as well as Share Run. | Read Run, Share Run |
| `get_agent_building_guide` | Return the guide the agent-building tools follow. | none |
| `create_agent` | Validate, fix and save a new agent from graph JSON. | Write Graph, Write Library, Read Library |
| `edit_agent` | Validate, fix and save a new version of an agent. Its webhook triggers move onto it only if the credential also has Run Agent. | Write Graph, Write Library |
| `customize_agent` | Adapt a marketplace agent and save it to your library. | Write Graph, Write Library |
| `validate_agent_graph` | Check graph JSON for errors without saving it. | none |
| `list_folders`, `create_folder`, `update_folder`, `move_folder`, `delete_folder`, `move_agents_to_folder` | Organize your library. | Read Library or Write Library |
| `list_schedules`, `delete_schedule`, `pause_schedule`, `resume_schedule` | See, remove, pause and resume scheduled runs. Resuming one also requires the Run Agent permission, since its runs start again. These reach every schedule `list_schedules` lists, an expert's routines and Otto's follow-ups included. A one-time schedule whose time has passed can't be resumed (`schedule_expired`), since it would run at once. | Read Schedule; Write Schedule (+ Run Agent to resume) |
| `list_presets`, `update_preset`, `delete_preset` | See, change, pause and remove saved run settings and webhook triggers. Turning one back on, or supplying new inputs without also pausing it, also requires the Run Agent permission. | Read Library or Write Library |
| `list_agent_triggers` | List an agent's webhook and scheduled triggers. | Read Library |
| `setup_agent_webhook_trigger` | Set up a webhook trigger that runs an agent on each event. | Write Library, Run Agent |
| `list_workspace_files`, `read_workspace_file`, `write_workspace_file`, `delete_workspace_file` | Work with files in your workspace. | Read Files or Write Files |
| `get_platform_info` | Your plan, credits and account details. | Read Credits |
| `search_docs`, `get_doc_page` | Search and read the AutoGPT documentation the instance has indexed. | none |

The tools a key can't use don't appear in its tool list at all. If an assistant says a tool is missing, add the permission to a new key and reconnect.

Each tool is listed with a title and four hints about what it does, which clients such as Claude and ChatGPT use to decide when to ask you before a call:

* `readOnlyHint`: the tool changes nothing.
* `destructiveHint`: it can change or delete something that already exists. `run_agent` counts, because a run does whatever the agent's blocks do, and so does `setup_agent_webhook_trigger`, because the trigger starts a run on every event.
* `idempotentHint`: repeating the same call changes nothing further.
* `openWorldHint`: it reaches the public web or a service outside your AutoGPT account, such as a webhook trigger's service or whatever a run calls.

`find_library_agent` is listed as changing something, because `write_graph_to` saves its result over a file in your workspace.

## Call the tools from code

An assistant learns each tool's arguments from the server, so you only need this section to call the tools from your own code. A tool returns one JSON object, sent as text in the first content part of its result. The object's `type` says what kind of answer it is and its `message` describes it in words.

A link to AutoGPT in a result, such as `library_agent_link` or a page the `message` names, is a full link to the platform that opens once you sign in. A self-hosted server sends full links only when `FRONTEND_BASE_URL` or `PLATFORM_BASE_URL` is set; without either, results keep the app's paths and `workspace://` references. A workspace file's `download_url` is the Files page, which lists your files when you're signed in, rather than a download link that would work for anyone who has it; sign in first if it shows nothing. It doesn't name the file, so refer to a file in later calls by its `file_id` or `path`.

Running an agent takes three calls:

| Tool | Arguments | What it returns |
| --- | --- | --- |
| `find_library_agent` | `query`: words from the agent's name or description | `{"type": "agents_found", "agents": [...]}`. Each agent's `id` is its library agent ID, and it comes with the agent's `input_schema` and `output_schema`. |
| `run_agent` | `library_agent_id`, `inputs` | `{"type": "execution_started", "execution_id": "..."}`, without outputs. If an input without a default is missing, nothing runs: you get `{"type": "agent_details"}` with a `message` that names the inputs to send. With `schedule_name` and `cron` it schedules the agent instead and returns `{"type": "schedule_created", "schedule_id": "...", "next_run_time": "..."}`; if the same schedule already exists, you get that one back with `"already_scheduled": true`. |
| `view_agent_output` | `library_agent_id` and `execution_id` | `{"execution": {"status": "COMPLETED", "outputs": {...}}}`. As in the REST API, each output is a [list of values](running-agents.md#read-the-outputs). The call returns at once; while the run is still going, the result's `check_after_seconds` says when to call it again. |

This script runs the quickstart's sample agent by name and prints its outputs:

{% code title="mcp_run_agent.py" lineNumbers="true" %}
```python
import asyncio
import json
import os
import time

import httpx2
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client

URL = os.environ["AUTOGPT_API_URL"].rstrip("/") + "/mcp/"
HEADERS = {"Authorization": f"Bearer {os.environ['AUTOGPT_API_KEY']}"}


def payload(result) -> dict:
    text = result.content[0].text
    if result.is_error:  # isError on version 1 of the SDK
        raise RuntimeError(text)
    data = json.loads(text)
    if data["type"] == "error":
        raise RuntimeError(data["message"])
    return data


async def run_agent(session: ClientSession, name: str, inputs: dict) -> dict:
    found = payload(await session.call_tool("find_library_agent", {"query": name}))
    matches = [agent for agent in found.get("agents", []) if agent["name"] == name]
    if len(matches) != 1:
        raise LookupError(f"{len(matches)} library agents are named {name!r}")
    agent_id = matches[0]["id"]

    started = payload(
        await session.call_tool("run_agent", {"library_agent_id": agent_id, "inputs": inputs})
    )
    if started["type"] != "execution_started":
        raise RuntimeError(started["message"])

    deadline, delay = time.monotonic() + 600, 2.0
    while True:
        output = payload(
            await session.call_tool(
                "view_agent_output",
                {"library_agent_id": agent_id, "execution_id": started["execution_id"]},
            )
        )
        execution = output["execution"]
        if execution["status"] in ("COMPLETED", "FAILED", "TERMINATED", "REVIEW"):
            return execution
        if time.monotonic() > deadline:
            raise TimeoutError(f"run {started['execution_id']} is still {execution['status']}")
        await asyncio.sleep(delay)
        delay = min(delay * 1.5, 15)


async def main():
    async with httpx2.AsyncClient(headers=HEADERS, timeout=60) as http:
        async with streamable_http_client(URL, http_client=http) as (read, write, *_):
            async with ClientSession(read, write) as session:
                await session.initialize()
                execution = await run_agent(session, "Hello from the API", {"name": "Ada"})
                print(execution["status"], execution["outputs"])


asyncio.run(main())
```
{% endcode %}

It prints `COMPLETED {'greeting': ['Hello, Ada!']}`. Change the name and inputs to run one of your own agents.

* `execution.status` is the status when the call returned. While the run is still going, the result carries `check_after_seconds`, when to call `view_agent_output` again: about when the run should be done, worked out from how long the workflow's recent runs took. Once a run has taken longer than usual, it's a wait that grows with how far the run has overrun, so a stuck run is checked less and less often. It's between 5 and 60 seconds, or 10 seconds with no history.
* Without `execution_id`, `view_agent_output` reads the agent's latest run and also lists recent runs in `available_executions`. Their statuses can lag behind, so read the status from `execution`.
* A call that fails or is refused has the result's `is_error` flag set. A refusal before the tool runs, such as an unknown tool or a missing permission, carries plain text. Anything the tool itself refuses carries its JSON, `{"type": "error", "message": "...", "error": "..."}`, where `error` is a stable code. So does an ID from another organization, although the server refuses it before the tool runs. The `payload` helper above handles both.
* An ID that names nothing is an error, and its code ends in `_not_found`, such as `agent_not_found`, `execution_not_found`, `folder_not_found` or `file_not_found`. Leave out an ID you don't mean to send rather than sending it empty: a tool may read an empty ID as one that names nothing, as left out (`list_schedules` then lists every schedule) or as missing (`update_preset` answers `missing_argument`). `move_agents_to_folder` answers `folder_not_found` when the folder is missing, and `not_found` when one of the workflows is. An ID from another organization gets a not-found error too. A search or list that finds nothing is not an error: `find_library_agent` returns `{"type": "no_results"}`, and the list tools return an empty list.

## Good to know

* `run_agent` checks an agent's inputs before it starts a run, which the REST API doesn't do. Calling it without `inputs` is a quick way to see what an agent needs.
* A call is held to the same rules as the REST API:
  * An argument the tool doesn't list is refused, so a typo fails loudly instead of being ignored.
  * Some arguments need a permission on top of the tool's own: scheduling with `run_agent` (`schedule_name` or `cron`) needs Write Schedule, running a marketplace agent by `username_agent_slug` needs Write Library, and reading or writing agent JSON through a workspace file (`agent_json_ref`, `write_graph_to`) needs Read Files or Write Files.
  * The key only reaches its own organization's agents, folders, runs and schedules, as in the REST API; an ID from another organization is not found.
  * Runs, uploads and searches count against the same [rate limits](api-conventions.md#rate-limits) as their REST endpoints, and a file written through `write_graph_to` counts as an upload. `run_agent` refuses to start a run on a zero balance, and doesn't offer `dry_run` here.
* Send the key once, in the `Authorization` header. A request that also sends `X-API-Key`, or two `Authorization` headers, is refused.
* On a self-hosted instance, an administrator can see under **Admin › OAuth Apps** whether an MCP client can [sign in with OAuth](#sign-in-with-oauth). The **MCP sign-in** card there names what stops it, the address the instance tells clients its server is at, the registered apps that may ask for every permission the tools need, and whether clients may register themselves. With no such app, it offers to register one with those permissions already ticked.
* A request to the server can be up to 10 MB, like any other API request, so `write_workspace_file` takes up to about 7 MB as `content_base64` (base64 adds a third). Upload a larger file with [`POST /files/upload`](running-agents.md), then use it by its ID.
* A tool's result is at most 100,000 characters. A longer one is cut in the middle, and `… (omitted N chars)…` marks the cut. `read_workspace_file` with `offset` or `length` returns at most 60,000 bytes of text a call, and its `message` says which characters it read, so continue from the last one.
* Runs started over MCP are ordinary runs: they show up in the app and in `GET /runs`, and they cost the same.
* To retry a `run_agent` call safely, for example after a timeout, send the same `idempotency_key` with it: a value you choose, of up to 255 characters. A blank key, empty or only spaces, counts as no key and protects nothing. The first call with that key starts the run. A repeat with the same arguments gets that run back instead of starting another, with its status as it is now, even when the first call failed or was cancelled after its run was queued. If your connection drops before a call answers, repeat it with the same key: you get back the run the first call started, or, if it never got as far as starting one, the run starts now. A repeat while the first call is still running fails with `idempotency_key_in_flight`; if that persists, the first call may have started a run it couldn't record, and `view_agent_output` lists only finished runs here, so have the user check the workflow's runs in AutoGPT before sending a new key, so the run isn't started twice. The same key with other arguments fails with `idempotency_key_reused`. When the server can't check the key, the call fails with `idempotency_unavailable` and starts nothing, so retry it shortly. A key that isn't a string of up to 255 characters fails with `idempotency_key_invalid`. A key lasts 24 hours, so use a new one for each new run. It works like the REST API's `Idempotency-Key` header, but a key doesn't carry across the two: within the same team, one already sent to the REST API fails here with `idempotency_key_reused`, and the REST API refuses one sent here with a 422. Keys are kept per team, so a key sent to the REST API for another team, chosen with `X-Team-Id`, doesn't match one sent here. A call that starts no run, such as one missing an input, frees its key, so the corrected call can send it again; if the server couldn't reach its key store to free it, the corrected call fails with `idempotency_key_reused`, so send it with a new key. A schedule ignores the key: a repeat gets back the schedule the first call created, but only once that call has created it, so a repeat sent while the first call is still running can create a second schedule. Wait for the first call's answer, or have the user check the workflow's schedules in AutoGPT, before repeating it.
* Where PostHog is configured, as on AutoGPT Cloud, the server records each `initialize`, tool list and tool call for your account: which tool, whether it worked, how long it took and which client called it. It never records a call's arguments, its result or an error message.
* On a self-hosted instance, `search_docs` returns results only after the instance has indexed its documentation.
* A self-hosted instance can also serve the server at a host of its own. Set `MCP_BASE_URL` for the backend to that host's origin, such as `https://mcp.example.com`, and send the host's traffic to the backend, keeping the request's own `Host` header, since that header is how the backend tells the host apart. The server then also answers at `https://mcp.example.com/mcp`, and that host serves nothing else.
* Unless the instance lets clients register themselves, a client can only [sign in with OAuth](#sign-in-with-oauth) when you give it a registered application's client ID. Otherwise, configure the API key header.
