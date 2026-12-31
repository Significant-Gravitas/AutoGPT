# AutoGPT Platform services and use cases (Docker Compose)

Diagrams of the services in `autogpt_platform/docker-compose.platform.yml` and `autogpt_platform/docker-compose.yml`, and of the calls between them in 19 use cases. Before you change a service, a queue, an RPC or a Redis channel, [Use cases by resource](#use-cases-by-resource) lists the use cases that go through it.

- **Snapshot:** [`835eab3`](https://github.com/Significant-Gravitas/AutoGPT/tree/835eab3dfedacd392c73bd48cbdee6ef4187d926/autogpt_platform) on `master` (2026-12-02). Services, ports and volumes come from the two Compose files. The calls between services come from the backend and frontend code. The stack was not started; everything here comes from reading the files.
- **How it was made:** Claude Code (Claude Opus 5.5) wrote the descriptions from the Compose files and the code. The SVG diagrams were drawn with an external tool (IceShore) and can't be regenerated from this repository. The tables are plain Markdown and can be edited.
- **Keeping it current:** This page is not generated in CI and is not updated automatically, and code changes don't need to update it. When this page and the code disagree, the code is right. If part of it goes out of date, fix the table or delete the diagram or the page.
- **Reading the diagrams:** **T** (Trigger) marks the call that starts each use case; the numbers 1, 2, … label the other calls and are not necessarily the order in which they happen. The table under each diagram lists the same calls.
- Paths are relative to `autogpt_platform/`. Request rates and user counts are left out, because the code doesn't state them; the only counts given are for fixed timers.

## Overview

![Overview of all services](platform-architecture-diagrams/overview.svg)

The overview is wide; open the image to see it at full size. Every line in it is a call in one of the use cases below. A label such as "+11 more" stands for further endpoints of the same service, which the use cases name.

## Use cases

| Use case | Starts with | Calls after the start |
|---|---|---|
| [Building and editing workflows in the builder](#building-and-editing-workflows-in-the-builder) | Browser session | 3 |
| [Running a workflow](#running-a-workflow) | HTTP request | 12 |
| [Live run updates in the browser](#live-run-updates-in-the-browser) | WebSocket | 3 |
| [Setting up a run schedule](#setting-up-a-run-schedule) | HTTP request | 5 |
| [Scheduled workflow runs](#scheduled-workflow-runs) | Timer | 8 |
| [Sending alert emails](#sending-alert-emails) | Timer | 5 |
| [Sending briefing emails](#sending-briefing-emails) | Timer | 5 |
| [Chatting with Otto](#chatting-with-otto) | Browser session | 14 |
| [File upload with virus scanning](#file-upload-with-virus-scanning) | HTTP request | 3 |
| [Using Otto from chat platforms](#using-otto-from-chat-platforms) | Webhook | 14 |
| [Linking a chat account](#linking-a-chat-account) | HTTP request | 2 |
| [Uploading images and videos for store listings](#uploading-images-and-videos-for-store-listings) | HTTP request | 2 |
| [Startup: database schema migration](#startup-database-schema-migration) | Container start | 0 |
| [Startup: publishing the skills catalog](#startup-publishing-the-skills-catalog) | Container start | 3 |
| [Startup: forming the Redis cluster](#startup-forming-the-redis-cluster) | Container start | 0 |
| [Sign-up confirmation, password reset and other account emails](#sign-up-confirmation-password-reset-and-other-account-emails) | HTTP request | 4 |
| [Cancelling a run](#cancelling-a-run) | HTTP request | 5 |
| [Event notification emails](#event-notification-emails) | Event | 4 |
| [Workflow runs started by integration webhooks](#workflow-runs-started-by-integration-webhooks) | Webhook | 6 |

"Calls after the start" counts the numbered rows in each use case's table.

## Services, volumes and networks

As defined in the two Compose files. **Ports** are the published `ports`; **Internal ports** are the `expose` entries, reachable only from other containers. **Source** links to the definition line.

### `autogpt_platform/docker-compose.platform.yml`

| Name | Kind | Image / build | Ports | Internal ports | Source |
|---|---|---|---|---|---|
| `migrate` | Application | `build: ../` |  |  | [L98](https://github.com/Significant-Gravitas/AutoGPT/blob/835eab3dfedacd392c73bd48cbdee6ef4187d926/autogpt_platform/docker-compose.platform.yml#L98) |
| `redis-0` | Key-value store | `redis:7` | 127.0.0.1:17000:17000 |  | [L147](https://github.com/Significant-Gravitas/AutoGPT/blob/835eab3dfedacd392c73bd48cbdee6ef4187d926/autogpt_platform/docker-compose.platform.yml#L147) |
| `redis-1` | Key-value store | `redis:7` | 127.0.0.1:17001:17001 |  | [L163](https://github.com/Significant-Gravitas/AutoGPT/blob/835eab3dfedacd392c73bd48cbdee6ef4187d926/autogpt_platform/docker-compose.platform.yml#L163) |
| `redis-2` | Key-value store | `redis:7` | 127.0.0.1:17002:17002 |  | [L170](https://github.com/Significant-Gravitas/AutoGPT/blob/835eab3dfedacd392c73bd48cbdee6ef4187d926/autogpt_platform/docker-compose.platform.yml#L170) |
| `redis-init` | One-shot job (`redis:7` image) | `redis:7` |  |  | [L186](https://github.com/Significant-Gravitas/AutoGPT/blob/835eab3dfedacd392c73bd48cbdee6ef4187d926/autogpt_platform/docker-compose.platform.yml#L186) |
| `falkordb` | Graph database | `falkordb/falkordb:v4.12.5` | 127.0.0.1:6380:6379, 127.0.0.1:3001:3000 |  | [L224](https://github.com/Significant-Gravitas/AutoGPT/blob/835eab3dfedacd392c73bd48cbdee6ef4187d926/autogpt_platform/docker-compose.platform.yml#L224) |
| `rabbitmq` | Message queue | `rabbitmq:4.1.4` | 127.0.0.1:5672:5672 |  | [L256](https://github.com/Significant-Gravitas/AutoGPT/blob/835eab3dfedacd392c73bd48cbdee6ef4187d926/autogpt_platform/docker-compose.platform.yml#L256) |
| `publish_skills` | Application | `${COMPOSE_PROJECT_NAME:-autogpt_platform}-backend:latest` |  |  | [L285](https://github.com/Significant-Gravitas/AutoGPT/blob/835eab3dfedacd392c73bd48cbdee6ef4187d926/autogpt_platform/docker-compose.platform.yml#L285) |
| `rest_server` | Application | `${COMPOSE_PROJECT_NAME:-autogpt_platform}-backend:latest` | 8006:8006 |  | [L306](https://github.com/Significant-Gravitas/AutoGPT/blob/835eab3dfedacd392c73bd48cbdee6ef4187d926/autogpt_platform/docker-compose.platform.yml#L306) |
| `executor` | Application | `${COMPOSE_PROJECT_NAME:-autogpt_platform}-backend:latest` |  | 8002 | [L345](https://github.com/Significant-Gravitas/AutoGPT/blob/835eab3dfedacd392c73bd48cbdee6ef4187d926/autogpt_platform/docker-compose.platform.yml#L345) |
| `copilot_executor` | Application | `${COMPOSE_PROJECT_NAME:-autogpt_platform}-backend:latest` |  | 8008 | [L387](https://github.com/Significant-Gravitas/AutoGPT/blob/835eab3dfedacd392c73bd48cbdee6ef4187d926/autogpt_platform/docker-compose.platform.yml#L387) |
| `websocket_server` | Application | `${COMPOSE_PROJECT_NAME:-autogpt_platform}-backend:latest` | 8001:8001 |  | [L429](https://github.com/Significant-Gravitas/AutoGPT/blob/835eab3dfedacd392c73bd48cbdee6ef4187d926/autogpt_platform/docker-compose.platform.yml#L429) |
| `database_manager` | Application | `${COMPOSE_PROJECT_NAME:-autogpt_platform}-backend:latest` |  | 8005 | [L463](https://github.com/Significant-Gravitas/AutoGPT/blob/835eab3dfedacd392c73bd48cbdee6ef4187d926/autogpt_platform/docker-compose.platform.yml#L463) |
| `scheduler_server` | Application | `${COMPOSE_PROJECT_NAME:-autogpt_platform}-backend:latest` |  | 8003 | [L498](https://github.com/Significant-Gravitas/AutoGPT/blob/835eab3dfedacd392c73bd48cbdee6ef4187d926/autogpt_platform/docker-compose.platform.yml#L498) |
| `notification_server` | Application | `${COMPOSE_PROJECT_NAME:-autogpt_platform}-backend:latest` |  | 8007 | [L535](https://github.com/Significant-Gravitas/AutoGPT/blob/835eab3dfedacd392c73bd48cbdee6ef4187d926/autogpt_platform/docker-compose.platform.yml#L535) |
| `platform_linking_manager` | Application | `${COMPOSE_PROJECT_NAME:-autogpt_platform}-backend:latest` |  | 8009 | [L569](https://github.com/Significant-Gravitas/AutoGPT/blob/835eab3dfedacd392c73bd48cbdee6ef4187d926/autogpt_platform/docker-compose.platform.yml#L569) |
| `frontend` | Application | `build: ../` | 3000:3000 |  | [L607](https://github.com/Significant-Gravitas/AutoGPT/blob/835eab3dfedacd392c73bd48cbdee6ef4187d926/autogpt_platform/docker-compose.platform.yml#L607) |
| `workspace-data` | Volume |  |  |  | [L657](https://github.com/Significant-Gravitas/AutoGPT/blob/835eab3dfedacd392c73bd48cbdee6ef4187d926/autogpt_platform/docker-compose.platform.yml#L657) |
| `store-media-data` | Volume |  |  |  | [L658](https://github.com/Significant-Gravitas/AutoGPT/blob/835eab3dfedacd392c73bd48cbdee6ef4187d926/autogpt_platform/docker-compose.platform.yml#L658) |
| `falkordb_data` † | Volume |  |  |  | [L659](https://github.com/Significant-Gravitas/AutoGPT/blob/835eab3dfedacd392c73bd48cbdee6ef4187d926/autogpt_platform/docker-compose.platform.yml#L659) |
| `app-network` | Network |  |  |  | [L662](https://github.com/Significant-Gravitas/AutoGPT/blob/835eab3dfedacd392c73bd48cbdee6ef4187d926/autogpt_platform/docker-compose.platform.yml#L662) |

### `autogpt_platform/docker-compose.yml`

| Name | Kind | Image / build | Ports | Internal ports | Source |
|---|---|---|---|---|---|
| `clamav` | Container | `clamav/clamav-debian:latest` | 127.0.0.1:3310:3310 |  | [L119](https://github.com/Significant-Gravitas/AutoGPT/blob/835eab3dfedacd392c73bd48cbdee6ef4187d926/autogpt_platform/docker-compose.yml#L119) |
| `db` | Database | `pgvector/pgvector:pg15` | 127.0.0.1:5432:5432 |  | [L164](https://github.com/Significant-Gravitas/AutoGPT/blob/835eab3dfedacd392c73bd48cbdee6ef4187d926/autogpt_platform/docker-compose.yml#L164) |
| `deps` | Container | `busybox` |  |  | [L198](https://github.com/Significant-Gravitas/AutoGPT/blob/835eab3dfedacd392c73bd48cbdee6ef4187d926/autogpt_platform/docker-compose.yml#L198) |
| `deps_backend` | Container | `busybox` |  |  | [L215](https://github.com/Significant-Gravitas/AutoGPT/blob/835eab3dfedacd392c73bd48cbdee6ef4187d926/autogpt_platform/docker-compose.yml#L215) |
| `clamav-data` † | Volume |  |  |  | [L8](https://github.com/Significant-Gravitas/AutoGPT/blob/835eab3dfedacd392c73bd48cbdee6ef4187d926/autogpt_platform/docker-compose.yml#L8) |
| `shared-network` | Network |  |  |  | [L4](https://github.com/Significant-Gravitas/AutoGPT/blob/835eab3dfedacd392c73bd48cbdee6ef4187d926/autogpt_platform/docker-compose.yml#L4) |

† Not drawn in the diagrams.

## Use cases by resource

Resources not listed here are not used by any use case. ‡ marks a call of the use case that its text describes but its diagram doesn't draw.

| Resource | Use cases |
|---|---|
| `migrate` | [Startup: database schema migration](#startup-database-schema-migration)<br>[Startup: publishing the skills catalog](#startup-publishing-the-skills-catalog) |
| `redis-0` | [Running a workflow](#running-a-workflow)<br>[Live run updates in the browser](#live-run-updates-in-the-browser)<br>[Scheduled workflow runs](#scheduled-workflow-runs)<br>[Sending alert emails](#sending-alert-emails)<br>[Sending briefing emails](#sending-briefing-emails)<br>[Chatting with Otto](#chatting-with-otto)<br>[Using Otto from chat platforms](#using-otto-from-chat-platforms)<br>[Startup: publishing the skills catalog](#startup-publishing-the-skills-catalog)<br>[Startup: forming the Redis cluster](#startup-forming-the-redis-cluster)<br>[Cancelling a run](#cancelling-a-run)<br>[Event notification emails](#event-notification-emails)<br>[Workflow runs started by integration webhooks](#workflow-runs-started-by-integration-webhooks) |
| `redis-1` | [Running a workflow](#running-a-workflow)<br>[Live run updates in the browser](#live-run-updates-in-the-browser)<br>[Scheduled workflow runs](#scheduled-workflow-runs)<br>[Sending alert emails](#sending-alert-emails)<br>[Sending briefing emails](#sending-briefing-emails)<br>[Chatting with Otto](#chatting-with-otto)<br>[Using Otto from chat platforms](#using-otto-from-chat-platforms)<br>[Startup: publishing the skills catalog](#startup-publishing-the-skills-catalog)<br>[Startup: forming the Redis cluster](#startup-forming-the-redis-cluster)<br>[Cancelling a run](#cancelling-a-run)<br>[Event notification emails](#event-notification-emails)<br>[Workflow runs started by integration webhooks](#workflow-runs-started-by-integration-webhooks) |
| `redis-2` | [Running a workflow](#running-a-workflow)<br>[Live run updates in the browser](#live-run-updates-in-the-browser)<br>[Scheduled workflow runs](#scheduled-workflow-runs)<br>[Sending alert emails](#sending-alert-emails)<br>[Sending briefing emails](#sending-briefing-emails)<br>[Chatting with Otto](#chatting-with-otto)<br>[Using Otto from chat platforms](#using-otto-from-chat-platforms)<br>[Startup: publishing the skills catalog](#startup-publishing-the-skills-catalog)<br>[Startup: forming the Redis cluster](#startup-forming-the-redis-cluster)<br>[Cancelling a run](#cancelling-a-run)<br>[Event notification emails](#event-notification-emails)<br>[Workflow runs started by integration webhooks](#workflow-runs-started-by-integration-webhooks) |
| `redis-init` | [Startup: forming the Redis cluster](#startup-forming-the-redis-cluster) |
| `falkordb` | [Chatting with Otto](#chatting-with-otto) |
| `rabbitmq` | [Running a workflow](#running-a-workflow)<br>[Scheduled workflow runs](#scheduled-workflow-runs)<br>[Sending alert emails](#sending-alert-emails)<br>[Sending briefing emails](#sending-briefing-emails)<br>[Chatting with Otto](#chatting-with-otto)<br>[Using Otto from chat platforms](#using-otto-from-chat-platforms)<br>[Cancelling a run](#cancelling-a-run)<br>[Event notification emails](#event-notification-emails)<br>[Workflow runs started by integration webhooks](#workflow-runs-started-by-integration-webhooks) |
| `publish_skills` | [Startup: publishing the skills catalog](#startup-publishing-the-skills-catalog) |
| `rest_server` | [Building and editing workflows in the builder](#building-and-editing-workflows-in-the-builder)<br>[Running a workflow](#running-a-workflow)<br>[Setting up a run schedule](#setting-up-a-run-schedule)<br>[Chatting with Otto](#chatting-with-otto)<br>[File upload with virus scanning](#file-upload-with-virus-scanning)<br>[Using Otto from chat platforms](#using-otto-from-chat-platforms)<br>[Linking a chat account](#linking-a-chat-account)<br>[Uploading images and videos for store listings](#uploading-images-and-videos-for-store-listings)<br>[Sign-up confirmation, password reset and other account emails](#sign-up-confirmation-password-reset-and-other-account-emails)<br>[Cancelling a run](#cancelling-a-run)<br>[Event notification emails](#event-notification-emails)<br>[Workflow runs started by integration webhooks](#workflow-runs-started-by-integration-webhooks) |
| `executor` | [Running a workflow](#running-a-workflow)<br>[Scheduled workflow runs](#scheduled-workflow-runs)<br>[Cancelling a run](#cancelling-a-run)<br>[Workflow runs started by integration webhooks](#workflow-runs-started-by-integration-webhooks) |
| `copilot_executor` | [Chatting with Otto](#chatting-with-otto)<br>[Using Otto from chat platforms](#using-otto-from-chat-platforms) |
| `websocket_server` | [Live run updates in the browser](#live-run-updates-in-the-browser)<br>[Chatting with Otto](#chatting-with-otto) |
| `database_manager` | [Running a workflow](#running-a-workflow)<br>[Live run updates in the browser](#live-run-updates-in-the-browser)<br>[Setting up a run schedule](#setting-up-a-run-schedule)<br>[Scheduled workflow runs](#scheduled-workflow-runs)<br>[Sending alert emails](#sending-alert-emails)<br>[Sending briefing emails](#sending-briefing-emails)<br>[Chatting with Otto](#chatting-with-otto)<br>[Using Otto from chat platforms](#using-otto-from-chat-platforms)<br>[Event notification emails](#event-notification-emails) |
| `scheduler_server` | [Setting up a run schedule](#setting-up-a-run-schedule)<br>[Scheduled workflow runs](#scheduled-workflow-runs)<br>[Sending alert emails](#sending-alert-emails)<br>[Sending briefing emails](#sending-briefing-emails)<br>[Event notification emails](#event-notification-emails) ‡ |
| `notification_server` | [Sending alert emails](#sending-alert-emails)<br>[Sending briefing emails](#sending-briefing-emails)<br>[Sign-up confirmation, password reset and other account emails](#sign-up-confirmation-password-reset-and-other-account-emails)<br>[Event notification emails](#event-notification-emails) |
| `platform_linking_manager` | [Using Otto from chat platforms](#using-otto-from-chat-platforms) |
| `frontend` | [Building and editing workflows in the builder](#building-and-editing-workflows-in-the-builder)<br>[Running a workflow](#running-a-workflow)<br>[Setting up a run schedule](#setting-up-a-run-schedule)<br>[Linking a chat account](#linking-a-chat-account)<br>[Sign-up confirmation, password reset and other account emails](#sign-up-confirmation-password-reset-and-other-account-emails)<br>[Cancelling a run](#cancelling-a-run) |
| `workspace-data` | [Running a workflow](#running-a-workflow)<br>[Scheduled workflow runs](#scheduled-workflow-runs)<br>[Chatting with Otto](#chatting-with-otto)<br>[File upload with virus scanning](#file-upload-with-virus-scanning)<br>[Using Otto from chat platforms](#using-otto-from-chat-platforms)<br>[Workflow runs started by integration webhooks](#workflow-runs-started-by-integration-webhooks) |
| `store-media-data` | [Uploading images and videos for store listings](#uploading-images-and-videos-for-store-listings) |
| `clamav` | [Running a workflow](#running-a-workflow)<br>[Scheduled workflow runs](#scheduled-workflow-runs)<br>[Chatting with Otto](#chatting-with-otto)<br>[File upload with virus scanning](#file-upload-with-virus-scanning)<br>[Using Otto from chat platforms](#using-otto-from-chat-platforms)<br>[Uploading images and videos for store listings](#uploading-images-and-videos-for-store-listings)<br>[Workflow runs started by integration webhooks](#workflow-runs-started-by-integration-webhooks) |
| `db` | [Building and editing workflows in the builder](#building-and-editing-workflows-in-the-builder)<br>[Running a workflow](#running-a-workflow)<br>[Live run updates in the browser](#live-run-updates-in-the-browser)<br>[Setting up a run schedule](#setting-up-a-run-schedule)<br>[Scheduled workflow runs](#scheduled-workflow-runs)<br>[Sending alert emails](#sending-alert-emails)<br>[Sending briefing emails](#sending-briefing-emails)<br>[Chatting with Otto](#chatting-with-otto)<br>[File upload with virus scanning](#file-upload-with-virus-scanning)<br>[Using Otto from chat platforms](#using-otto-from-chat-platforms)<br>[Linking a chat account](#linking-a-chat-account)<br>[Startup: database schema migration](#startup-database-schema-migration)<br>[Startup: publishing the skills catalog](#startup-publishing-the-skills-catalog)<br>[Sign-up confirmation, password reset and other account emails](#sign-up-confirmation-password-reset-and-other-account-emails)<br>[Cancelling a run](#cancelling-a-run)<br>[Workflow runs started by integration webhooks](#workflow-runs-started-by-integration-webhooks) |

## Use case details

### Building and editing workflows in the builder

- **Starts with:** Browser session · HTTP :3000 · Platform users → `frontend`
- **Calls after the start:** 3 · [Back to the list](#use-cases)

Users lay out blocks in the browser builder and save the workflow.
Next.js serves the screens; API calls go through `/api/proxy` to `rest_server`, whose `/api/graphs` and `/api/blocks` read and write PostgreSQL.
Better Auth, embedded in the `frontend`, checks sign-in against PostgreSQL.

**T** (Trigger) marks the call that starts this use case. The numbers 1, 2, … label the other calls; they are not necessarily the order in which the calls happen. The table below lists the same calls.

![Building and editing workflows in the builder](platform-architecture-diagrams/workflow-building.svg)

#### Processing flow

| # | From → To | Title | Port |
|---|---|---|---|
| T | Platform users → `frontend` | Browser session | 3000 |
| 1 | `frontend` → `rest_server` | REST API (/api/graphs, /api/blocks) | 8006 |
| 2 | `frontend` → `db` | PostgreSQL (auth tables) | 5432 |
| 3 | `rest_server` → `db` | PostgreSQL (platform schema) | 5432 |

- **T.** Browser use of the `frontend` (port 3000).
- **1.** Next.js `/api/proxy` relays the call with the sign-in token to `rest_server` (`http://rest_server:8006/api`).
- **2.** Better Auth checks sign-in and sessions in tables in the platform schema.
- **3.** `rest_server` reads and saves workflow definitions via Prisma (the block list is built from code and served from cache, not read from the database).

### Running a workflow

- **Starts with:** HTTP request · HTTP :3000 · Platform users → `frontend`
- **Calls after the start:** 12 · [Back to the list](#use-cases)

A user starts a run from the Run button (`POST /api/graphs/{id}/execute/{version}`) or with an API key on `/external-api/v1`.
`rest_server` creates the run record and puts it on `graph_execution_queue_v2` in RabbitMQ; `executor` takes it and runs the blocks in order.
Blocks call LLMs and external APIs; results go to PostgreSQL through `database_manager` and progress to Redis.
Files that blocks output are scanned with ClamAV and stored in the workspace.

**T** (Trigger) marks the call that starts this use case. The numbers 1, 2, … label the other calls; they are not necessarily the order in which the calls happen. The table below lists the same calls.

![Running a workflow](platform-architecture-diagrams/workflow-run.svg)

#### Processing flow

| # | From → To | Title | Port |
|---|---|---|---|
| T | Platform users → `frontend` | Run button or API call | 3000 |
| 1 | `frontend` → `rest_server` | Run endpoint (execute) | 8006 |
| 2 | `rest_server` → `db` | PostgreSQL (run records) | 5432 |
| 3 | `rest_server` → `rabbitmq` | graph_execution_queue_v2 | 5672 |
| 4 | `rabbitmq` → `executor` | executor | 5672 |
| 5 | `executor` → `database_manager` | database_manager (RPC) | 8005 |
| 6 | `database_manager` → `db` | PostgreSQL (platform schema) | 5432 |
| 7 | `executor` → LLM APIs (OpenAI, Anthropic, OpenRouter, etc.) | LLM APIs | 443 |
| 8 | `executor` → External services called by blocks | External APIs | 443 |
| 9 | `executor` → `redis-0`, `redis-1`, `redis-2` | Redis (execution events) | 17000, 17001, 17002 |
| 10 | `rest_server` → `redis-0`, `redis-1`, `redis-2` | Redis (execution events) | 17000, 17001, 17002 |
| 11 | `executor` → `clamav` | ClamAV (clamd) | 3310 |
| 12 | `executor` → `workspace-data` | workspace-data volume |  |

- **T.** One call per run request.
- **1.** `/api/proxy` relays to the run endpoint on `rest_server`. Calls to `/external-api/v1` with an API key reach `rest_server` directly, without `frontend`.
- **2.** Checks the balance and creates the run and node records.
- **3.** Publishes to the `graph_execution` exchange (DIRECT) with routing key `graph_execution.run`.
- **4.** `executor` consumes the queue and runs the nodes in order, with a long consumer timeout for long runs.
- **5.** Reads and writes node inputs, outputs and status through RPC to `database_manager`, at least once per node.
- **6.** `database_manager` reads and writes PostgreSQL with Prisma.
- **7.** LLM blocks call external LLMs; how often per run depends on the workflow.
- **8.** Integration blocks call external APIs.
- **9.** Publishes run and node status changes to a per-run and a per-workflow channel.
- **10.** After publishing to RabbitMQ, emits the first (QUEUED) event to Redis (`backend/backend/executor/utils.py`).
- **11.** Before a block's file output is stored, streams it to clamd for scanning (`backend/backend/util/workspace.py` `write_file`).
- **12.** Blocks that output files store them in the user's workspace: the `workspace-data` volume when no GCS bucket is configured (GCS otherwise). `rest_server` serves them at `GET /api/workspace/files/{file_id}/download` (stored by `backend/backend/util/file.py` `store_media_file`).

### Live run updates in the browser

- **Starts with:** WebSocket · WEBSOCKET :8001 · Platform users → `websocket_server`
- **Calls after the start:** 3 · [Back to the list](#use-cases)

The UI connects to `/ws` on `websocket_server` and subscribes to a run (`subscribe_graph_execution`) or all runs of a workflow (`subscribe_graph_executions`).
`websocket_server` subscribes to the matching Redis channels and forwards the events.

**T** (Trigger) marks the call that starts this use case. The numbers 1, 2, … label the other calls; they are not necessarily the order in which the calls happen. The table below lists the same calls.

![Live run updates in the browser](platform-architecture-diagrams/live-updates.svg)

#### Processing flow

| # | From → To | Title | Port |
|---|---|---|---|
| T | Platform users → `websocket_server` | WebSocket connection | 8001 |
| 1 | `websocket_server` → `redis-0`, `redis-1`, `redis-2` | Redis (execution events) | 17000, 17001, 17002 |
| 2 | `websocket_server` → `database_manager` | database_manager (RPC, :8005) | 8005 |
| 3 | `database_manager` → `db` | PostgreSQL | 5432 |

- **T.** The browser connects to `ws://<host>:8001/ws`; `websocket_server` checks the sign-in JWT.
- **1.** Receives the subscribed execution channels (`execution_event/...`) and the per-connection `notification_event/<user_id>` from Redis (`backend/backend/api/conn_manager.py`).
- **2.** Reads run metadata when subscribing to a single run (`subscribe_graph_execution`), and on each message whether the user is banned (Better Auth ban, cached) or has closed the account, through `database_manager` RPC (`websocket_server` does not use Prisma; `backend/backend/api/conn_manager.py`, `backend/backend/data/user.py`).
- **3.** `database_manager` reads via Prisma.

### Setting up a run schedule

- **Starts with:** HTTP request · HTTP :3000 · Platform users → `frontend`
- **Calls after the start:** 5 · [Back to the list](#use-cases)

A user registers a recurring run for a workflow (`POST /api/graphs/{graph_id}/schedules`).
`rest_server` asks `scheduler_server` over RPC, and APScheduler writes the job to the job tables in PostgreSQL.

**T** (Trigger) marks the call that starts this use case. The numbers 1, 2, … label the other calls; they are not necessarily the order in which the calls happen. The table below lists the same calls.

![Setting up a run schedule](platform-architecture-diagrams/schedule-setup.svg)

#### Processing flow

| # | From → To | Title | Port |
|---|---|---|---|
| T | Platform users → `frontend` | Schedule create, update or delete | 3000 |
| 1 | `frontend` → `rest_server` | Schedule endpoint (schedules) | 8006 |
| 2 | `rest_server` → `scheduler_server` | scheduler_server (RPC) | 8003 |
| 3 | `scheduler_server` → `db` | PostgreSQL (job tables) | 5432 |
| 4 | `scheduler_server` → `database_manager` | database_manager (RPC, :8005) | 8005 |
| 5 | `rest_server` → `db` | PostgreSQL | 5432 |

- **T.** One call per schedule create, update or delete.
- **1.** `/api/proxy` relays to the schedule endpoint on `rest_server`.
- **2.** Calls `add_execution_schedule` and related methods on `scheduler_server` over RPC.
- **3.** Writes the job to the APScheduler job table (`apscheduler_jobs`) through SQLAlchemy on `DIRECT_URL`.
- **4.** Before registering, validates the workflow and inputs through `database_manager` (`backend/backend/executor/scheduler.py`).
- **5.** Before calling the RPC, `rest_server` reads the workflow via Prisma (`backend/backend/api/features/schedules/routes.py`).

### Scheduled workflow runs

- **Starts with:** Timer · AMQP :5672 · `scheduler_server` → `rabbitmq`
- **Calls after the start:** 8 · [Back to the list](#use-cases)

At the cron times users set, `scheduler_server` runs `execute_graph` and puts the run on RabbitMQ.
From there it is the same as a run started from the UI: `executor` runs the blocks.
Before publishing, `scheduler_server` creates the run record through `database_manager` over RPC on :8005 (`backend/backend/executor/scheduler.py`, `backend/backend/executor/utils.py`; not drawn).
After publishing, it emits a QUEUED event to Redis (not drawn).

**T** (Trigger) marks the call that starts this use case. The numbers 1, 2, … label the other calls; they are not necessarily the order in which the calls happen. The table below lists the same calls.

![Scheduled workflow runs](platform-architecture-diagrams/scheduled-run.svg)

#### Processing flow

| # | From → To | Title | Port |
|---|---|---|---|
| T | `scheduler_server` → `rabbitmq` | APScheduler cron job | 5672 |
| 1 | `rabbitmq` → `executor` | executor | 5672 |
| 2 | `executor` → `database_manager` | database_manager (RPC) | 8005 |
| 3 | `database_manager` → `db` | PostgreSQL (platform schema) | 5432 |
| 4 | `executor` → LLM APIs (OpenAI, Anthropic, OpenRouter, etc.) | LLM APIs | 443 |
| 5 | `executor` → External services called by blocks | External APIs | 443 |
| 6 | `executor` → `redis-0`, `redis-1`, `redis-2` | Redis (execution events) | 17000, 17001, 17002 |
| 7 | `executor` → `clamav` | ClamAV (clamd) | 3310 |
| 8 | `executor` → `workspace-data` | workspace-data volume |  |

- **T.** Publishes one run per scheduled time (`graph_execution.run`). The run record is created through `database_manager`.
- **1.** `executor` consumes the queue and runs the nodes in order.
- **2.** Reads and writes node inputs, outputs and status through RPC to `database_manager`.
- **3.** `database_manager` reads and writes PostgreSQL with Prisma.
- **4.** LLM blocks call external LLMs.
- **5.** Integration blocks call external APIs.
- **6.** Publishes run and node status changes to Redis.
- **7.** Before a block's file output is stored, streams it to clamd for scanning (`backend/backend/util/workspace.py` `write_file`).
- **8.** Blocks that output files store them in the user's workspace: the `workspace-data` volume when no GCS bucket is configured (GCS otherwise).

### Sending alert emails

- **Starts with:** Timer · HTTP :8007 · `scheduler_server` → `notification_server`
- **Calls after the start:** 5 · [Back to the list](#use-cases)

Every 60 seconds `scheduler_server` calls `flush_matured_alerts` on `notification_server` over RPC.
Alerts past the ten-minute debounce (expired auth, repeated failures, awaiting review and others) are combined into one mail per user and sent through Postmark.
Alerts such as low balance are rows that `executor` writes to the AlertCondition table via `database_manager` `raise_alert_condition` (`backend/backend/executor/billing.py`); they are sent here after a 10-minute wait.
Uses Redis `claim_once` to avoid double sends.

**T** (Trigger) marks the call that starts this use case. The numbers 1, 2, … label the other calls; they are not necessarily the order in which the calls happen. The table below lists the same calls.

![Sending alert emails](platform-architecture-diagrams/alert-delivery.svg)

#### Processing flow

| # | From → To | Title | Port |
|---|---|---|---|
| T | `scheduler_server` → `notification_server` | APScheduler job, every 60 s | 8007 |
| 1 | `notification_server` → `database_manager` | database_manager (RPC) | 8005 |
| 2 | `database_manager` → `db` | PostgreSQL (platform schema) | 5432 |
| 3 | `notification_server` → `rabbitmq` | notifications queues | 5672 |
| 4 | `notification_server` → Postmark (email delivery) | Postmark | 443 |
| 5 | `notification_server` → `redis-0`, `redis-1`, `redis-2` | Redis (send claims) | 17000, 17001, 17002 |

- **T.** APScheduler interval job every 60 seconds (`flush_matured_alerts`): 40,320-44,640 a month.
- **1.** Reads due users, notification preferences and pending alerts or run results through RPC to `database_manager`.
- **2.** `database_manager` reads PostgreSQL with Prisma and records what was sent.
- **3.** Publishes per-user work (`notification.work`) and mail (`notification.user`) to the notifications exchange and consumes them itself.
- **4.** Sends the mail through the Postmark API (one combined mail per user).
- **5.** Claims each per-user pass once in Redis before sending, so a redelivered message doesn't send a second email (`claim_once` in `backend/backend/notifications/briefing_runner.py` and `backend/backend/notifications/dedupe.py`). The email is also counted against the user's daily email limit and skipped once the limit is reached (`claim_daily_send`, called from `backend/backend/notifications/notifications.py`).

### Sending briefing emails

- **Starts with:** Timer · HTTP :8007 · `scheduler_server` → `notification_server`
- **Calls after the start:** 5 · [Back to the list](#use-cases)

At :30 every hour `scheduler_server` calls `send_due_briefings` on `notification_server` over RPC.
Briefings are built for users whose local time is about 07:30 and sent through Postmark.
Uses Redis `claim_once` to avoid double sends.

**T** (Trigger) marks the call that starts this use case. The numbers 1, 2, … label the other calls; they are not necessarily the order in which the calls happen. The table below lists the same calls.

![Sending briefing emails](platform-architecture-diagrams/briefing-delivery.svg)

#### Processing flow

| # | From → To | Title | Port |
|---|---|---|---|
| T | `scheduler_server` → `notification_server` | APScheduler job, at :30 every hour | 8007 |
| 1 | `notification_server` → `database_manager` | database_manager (RPC) | 8005 |
| 2 | `database_manager` → `db` | PostgreSQL (platform schema) | 5432 |
| 3 | `notification_server` → `rabbitmq` | notifications queues | 5672 |
| 4 | `notification_server` → Postmark (email delivery) | Postmark | 443 |
| 5 | `notification_server` → `redis-0`, `redis-1`, `redis-2` | Redis (send claims) | 17000, 17001, 17002 |

- **T.** APScheduler cron job "30 * * * *" (`send_due_briefings`): 672-744 a month.
- **1.** Reads due users, notification preferences and pending alerts or run results through RPC to `database_manager`.
- **2.** `database_manager` reads PostgreSQL with Prisma and records what was sent.
- **3.** Publishes per-user work (`notification.work`) and mail (`notification.user`) to the notifications exchange and consumes them itself.
- **4.** Sends the mail through the Postmark API (one combined mail per user).
- **5.** Claims each per-user pass once in Redis before sending, so a redelivered message doesn't send a second email (`claim_once` in `backend/backend/notifications/briefing_runner.py` and `backend/backend/notifications/dedupe.py`). The email is also counted against the user's daily email limit and skipped once the limit is reached (`claim_daily_send`, called from `backend/backend/notifications/notifications.py`).

### Chatting with Otto

Otto is the chat assistant. In the code and the Compose files it is `copilot` (`copilot_executor`, `copilot_execution`).

- **Starts with:** Browser session · HTTP :8006 · Platform users → `rest_server`
- **Calls after the start:** 14 · [Back to the list](#use-cases)

A user sends a message to Otto (`POST /api/chat/sessions/{id}/stream`).
`rest_server` saves it, creates a reply stream in Redis and puts the turn on `copilot_execution_queue_v2` in RabbitMQ.
`copilot_executor` calls the LLM and writes the reply to the stream, which `rest_server` returns to the UI over SSE.
Conversation memory lives in FalkorDB through Graphiti.

**T** (Trigger) marks the call that starts this use case. The numbers 1, 2, … label the other calls; they are not necessarily the order in which the calls happen. The table below lists the same calls.

![Chatting with Otto](platform-architecture-diagrams/otto-chat.svg)

#### Processing flow

| # | From → To | Title | Port |
|---|---|---|---|
| T | Platform users → `rest_server` | Chat message | 8006 |
| 1 | `rest_server` → `db` | PostgreSQL (chats) | 5432 |
| 2 | `rest_server` → `redis-0`, `redis-1`, `redis-2` | Redis (reply streams) | 17000, 17001, 17002 |
| 3 | `rest_server` → `rabbitmq` | copilot_execution_queue_v2 | 5672 |
| 4 | `rabbitmq` → `copilot_executor` | copilot_executor | 5672 |
| 5 | `copilot_executor` → LLM APIs (OpenAI, Anthropic, OpenRouter, etc.) | LLM APIs | 443 |
| 6 | `copilot_executor` → `redis-0`, `redis-1`, `redis-2` | Redis (reply streams) | 17000, 17001, 17002 |
| 7 | `copilot_executor` → `database_manager` | database_manager (RPC) | 8005 |
| 8 | `database_manager` → `db` | PostgreSQL (chats) | 5432 |
| 9 | `copilot_executor` → `falkordb` | FalkorDB (memory) | 6379 |
| 10 | `copilot_executor` → `workspace-data` | workspace-data volume |  |
| 11 | `copilot_executor` → `redis-0`, `redis-1`, `redis-2` | Redis (notification_event) | 17000, 17001, 17002 |
| 12 | `redis-0`, `redis-1`, `redis-2` → `websocket_server` | websocket_server | 17000, 17001, 17002 |
| 13 | `websocket_server` → Platform users | Browser (WebSocket, :8001) | 8001 |
| 14 | `copilot_executor` → `clamav` | ClamAV (clamd) | 3310 |

- **T.** The browser connects straight to `rest_server` (:8006) to send turns and receive the SSE stream (bypassing Next.js; `frontend/src/app/(platform)/copilot/copilotStreamTransport.ts`). The page itself is served by `frontend`.
- **1.** Saves the user message and the session.
- **2.** Creates the reply stream and keeps reading it with XREAD to return the reply to the UI.
- **3.** Publishes the turn to the `copilot_execution` exchange with routing key `copilot.run`.
- **4.** `copilot_executor` consumes the queue and processes the turn. A turn whose chat is still locked, by a pod that was killed for example, waits in `copilot_execution_lock_wait_v1`, which returns it to the queue every 10 seconds.
- **5.** Calls an LLM such as Anthropic (direct or through OpenRouter). Tool use takes several round trips per turn.
- **6.** Writes reply chunks to the Redis stream.
- **7.** Calls `database_manager` over RPC to read the history and save the reply.
- **8.** `database_manager` reads and writes the chat with Prisma.
- **9.** Searches and writes conversation memory through Graphiti.
- **10.** Otto's tools read and write workspace files (`workspace-data` volume).
- **11.** When a turn completes, publishes `copilot_completion` to `notification_event/<user_id>` in Redis (`backend/backend/copilot/stream_registry.py`).
- **12.** `websocket_server` receives `copilot_completion` on `notification_event/<user_id>` in Redis, which it subscribes to for each browser connection (`backend/backend/api/conn_manager.py`). With no browser open, nobody receives it.
- **13.** `websocket_server` pushes it to the browser as a WebSocket notification message (`backend/backend/api/conn_manager.py`).
- **14.** Files that Otto's tools write are streamed to clamd for scanning first (`backend/backend/copilot/tools/workspace_files.py`, `WorkspaceManager.write_file`).

### File upload with virus scanning

- **Starts with:** HTTP request · HTTP :8006 · Platform users → `rest_server`
- **Calls after the start:** 3 · [Back to the list](#use-cases)

A user uploads a file to the workspace (`POST /api/workspace/files/upload`, straight from the browser to `rest_server`).
`rest_server` scans it with ClamAV, stores clean files on the `workspace-data` volume when no GCS bucket is configured (GCS otherwise), and records them in PostgreSQL (storage: `backend/backend/util/workspace_storage.py`; record: `backend/backend/util/workspace.py`).

**T** (Trigger) marks the call that starts this use case. The numbers 1, 2, … label the other calls; they are not necessarily the order in which the calls happen. The table below lists the same calls.

![File upload with virus scanning](platform-architecture-diagrams/file-upload.svg)

#### Processing flow

| # | From → To | Title | Port |
|---|---|---|---|
| T | Platform users → `rest_server` | File upload | 8006 |
| 1 | `rest_server` → `clamav` | ClamAV (clamd) | 3310 |
| 2 | `rest_server` → `workspace-data` | workspace-data volume |  |
| 3 | `rest_server` → `db` | PostgreSQL (file records) | 5432 |

- **T.** The browser POSTs straight to `rest_server` (:8006) to avoid the Next.js body limit (`frontend/src/lib/direct-upload.ts`).
- **1.** Streams the file to clamd for scanning (`CLAMAV_SERVICE_HOST=clamav`).
- **2.** Writes scanned files to the `workspace-data` volume when no GCS bucket is configured (`PRIVATE_USER_DATA_BUCKET` etc. empty).
- **3.** Saves the file record (name, size, location).

### Using Otto from chat platforms

- **Starts with:** Webhook · HTTP :8006 · Chat platforms (Slack, Telegram, Teams) → `rest_server`
- **Calls after the start:** 14 · [Back to the list](#use-cases)

When users message the Otto bot on Slack, Telegram or Teams, each platform posts to a webhook receiver on `rest_server`.
`rest_server` asks `platform_linking_manager` over RPC to resolve the link and start the turn, which `copilot_executor` processes via RabbitMQ.
The reply is read from the Redis stream and posted back.
Files attached to a message are downloaded by `rest_server` and passed to `platform_linking_manager` (`upload_workspace_file` over RPC), which scans them with ClamAV and stores them in the workspace (`backend/backend/copilot/bot/attachments.py`).
`rest_server` mounts a platform's webhook receiver only when that platform's key is set. `platform_linking_manager` starts only with the Compose profile `bot`.

**T** (Trigger) marks the call that starts this use case. The numbers 1, 2, … label the other calls; they are not necessarily the order in which the calls happen. The table below lists the same calls.

![Using Otto from chat platforms](platform-architecture-diagrams/otto-from-chat-platforms.svg)

#### Processing flow

| # | From → To | Title | Port |
|---|---|---|---|
| T | Chat platforms (Slack, Telegram, Teams) → `rest_server` | Webhook POST from the chat platform | 8006 |
| 1 | `rest_server` → `platform_linking_manager` | platform_linking_manager (RPC) | 8009 |
| 2 | `platform_linking_manager` → `database_manager` | database_manager (RPC) | 8005 |
| 3 | `database_manager` → `db` | PostgreSQL (links and chats) | 5432 |
| 4 | `platform_linking_manager` → `rabbitmq` | copilot_execution_queue_v2 | 5672 |
| 5 | `rabbitmq` → `copilot_executor` | copilot_executor | 5672 |
| 6 | `copilot_executor` → LLM APIs (OpenAI, Anthropic, OpenRouter, etc.) | LLM APIs | 443 |
| 7 | `copilot_executor` → `redis-0`, `redis-1`, `redis-2` | Redis (reply streams) | 17000, 17001, 17002 |
| 8 | `rest_server` → `redis-0`, `redis-1`, `redis-2` | Redis (reply streams) | 17000, 17001, 17002 |
| 9 | `rest_server` → Chat platforms (Slack, Telegram, Teams) | Chat platform APIs | 443 |
| 10 | `platform_linking_manager` → `redis-0`, `redis-1`, `redis-2` | Redis (session metadata) | 17000, 17001, 17002 |
| 11 | `platform_linking_manager` → `clamav` | ClamAV (clamd) | 3310 |
| 12 | `platform_linking_manager` → `workspace-data` | workspace-data volume |  |
| 13 | `copilot_executor` → `clamav` | ClamAV (clamd) | 3310 |
| 14 | `copilot_executor` → `workspace-data` | workspace-data volume |  |

- **T.** The chat platform's server posts each message to a webhook (e.g. `/api/copilot-webhooks/teams/messages`).
- **1.** Calls `resolve_user_link`, `ensure_chat_session`, `start_chat_turn` and others over RPC.
- **2.** Reads and writes links and chats through RPC to `database_manager`.
- **3.** `database_manager` reads and writes with Prisma.
- **4.** Publishes the turn to the `copilot_execution` exchange (`dispatch_turn`).
- **5.** `copilot_executor` consumes the queue and processes the turn.
- **6.** Calls the LLM.
- **7.** Writes reply chunks to the Redis stream.
- **8.** The handler on `rest_server` subscribes to the stream to receive the reply.
- **9.** Posts the reply back through the chat platform's API (sometimes split into several posts).
- **10.** `dispatch_turn` writes session metadata to Redis before publishing (`backend/backend/copilot/executor/utils.py`).
- **11.** Files attached to a message are streamed to clamd for scanning (`backend/backend/platform_linking/chat.py`, `WorkspaceManager.write_file`).
- **12.** Stores scanned attachments in the chat's workspace folder for Otto to read: the `workspace-data` volume when no GCS bucket is configured (GCS otherwise).
- **13.** Files that Otto's tools write are streamed to clamd for scanning first (`backend/backend/copilot/tools/workspace_files.py`, `WorkspaceManager.write_file`).
- **14.** Otto's tools read and write workspace files: the `workspace-data` volume when no GCS bucket is configured (GCS otherwise).

### Linking a chat account

- **Starts with:** HTTP request · HTTP :3000 · Platform users → `frontend`
- **Calls after the start:** 2 · [Back to the list](#use-cases)

The user opens the link the bot issued with `/setup` and approves it on the `/link` page of the `frontend`.
`/api/platform-linking/tokens/{token}/confirm` on `rest_server` (or `/user-tokens/{token}/confirm` for a personal DM link) writes the link to PostgreSQL.

**T** (Trigger) marks the call that starts this use case. The numbers 1, 2, … label the other calls; they are not necessarily the order in which the calls happen. The table below lists the same calls.

![Linking a chat account](platform-architecture-diagrams/account-linking.svg)

#### Processing flow

| # | From → To | Title | Port |
|---|---|---|---|
| T | Platform users → `frontend` | Link approval | 3000 |
| 1 | `frontend` → `rest_server` | Linking endpoint (/api/platform-linking) | 8006 |
| 2 | `rest_server` → `db` | PostgreSQL (links) | 5432 |

- **T.** One call per link approval.
- **1.** `/api/proxy` relays to the linking endpoint on `rest_server`.
- **2.** Checks the token and writes the link between the chat account and the user.

### Uploading images and videos for store listings

- **Starts with:** HTTP request · HTTP :8006 · Platform users → `rest_server`
- **Calls after the start:** 2 · [Back to the list](#use-cases)

A user uploads images and videos for a marketplace (store) listing (`POST /api/store/submissions/media`, straight from the browser to `rest_server`).
`rest_server` scans them with ClamAV and, when no GCS bucket is configured, stores clean files on the `store-media-data` volume (`backend/backend/api/features/store/media.py`, `backend/backend/api/features/store/local_media.py`); `GET /api/store/media/...` serves them from the volume.

**T** (Trigger) marks the call that starts this use case. The numbers 1, 2, … label the other calls; they are not necessarily the order in which the calls happen. The table below lists the same calls.

![Uploading images and videos for store listings](platform-architecture-diagrams/store-media-upload.svg)

#### Processing flow

| # | From → To | Title | Port |
|---|---|---|---|
| T | Platform users → `rest_server` | Media upload | 8006 |
| 1 | `rest_server` → `clamav` | ClamAV (clamd) | 3310 |
| 2 | `rest_server` → `store-media-data` | store-media-data volume |  |

- **T.** The browser POSTs straight to `rest_server` (:8006) (`uploadSubmissionMediaDirect`, `frontend/src/lib/direct-upload.ts`).
- **1.** Streams the file to clamd for scanning (`CLAMAV_SERVICE_HOST=clamav`).
- **2.** Writes scanned images and videos to the `store-media-data` volume (when no GCS bucket is configured).

### Startup: database schema migration

- **Starts with:** Container start · POSTGRESQL :5432 · `migrate` → `db`
- **Calls after the start:** 0 · [Back to the list](#use-cases)

On `docker compose up`, the `migrate` container starts once `db` is healthy, brings the PostgreSQL schema up to date with `prisma migrate deploy` and exits (restarts on failure: `restart: on-failure`).

**T** (Trigger) marks the call that starts this use case. The numbers 1, 2, … label the other calls; they are not necessarily the order in which the calls happen. The table below lists the same calls.

![Startup: database schema migration](platform-architecture-diagrams/startup-migrate.svg)

#### Processing flow

| # | From → To | Title | Port |
|---|---|---|---|
| T | `migrate` → `db` | prisma migrate deploy | 5432 |

- **T.** Runs `prisma migrate deploy`.

No further calls after the start.

### Startup: publishing the skills catalog

- **Starts with:** Container start · `migrate` → `publish_skills`
- **Calls after the start:** 3 · [Back to the list](#use-cases)

Compose starts `publish_skills` once `migrate` exits successfully (`depends_on`); the T arrow shows this start order, not a call.
`publish_skills` reads the skills catalog from GitHub, publishes it to the marketplace, clears the Redis cache and exits (`backend/backend/cli/publish_skills_catalog.py`, `backend/backend/api/features/store/skill_db.py`).
Since AutoGPT #17742, after this snapshot, the catalog ships in the image and GitHub is read only when `--repo`/`--ref` or `SKILLS_CATALOG_REPO`/`SKILLS_CATALOG_REF` is set.

**T** (Trigger) marks the call that starts this use case. The numbers 1, 2, … label the other calls; they are not necessarily the order in which the calls happen. The table below lists the same calls.

![Startup: publishing the skills catalog](platform-architecture-diagrams/startup-skills.svg)

#### Processing flow

| # | From → To | Title | Port |
|---|---|---|---|
| T | `migrate` → `publish_skills` | Started after migrate succeeds (not a call) |  |
| 1 | `publish_skills` → GitHub (skills catalog source) | GitHub (skills catalog) | 443 |
| 2 | `publish_skills` → `db` | PostgreSQL (store tables) | 5432 |
| 3 | `publish_skills` → `redis-0`, `redis-1`, `redis-2` | Redis (skill cache) | 17000, 17001, 17002 |

- **T.** Compose starts the `publish_skills` container once `migrate` has exited successfully. This is the start order, not a call between containers.
- **1.** Downloads the skills catalog from GitHub.
- **2.** Writes the catalog to the store tables in PostgreSQL (`backend/backend/api/features/store/skill_catalog.py`).
- **3.** Drops the cached active versions in Redis (`backend/backend/api/features/store/skill_db.py`).

### Startup: forming the Redis cluster

- **Starts with:** Container start · REDIS :17000,17001,17002 · `redis-init` → `redis-0`, `redis-1`, `redis-2`
- **Calls after the start:** 0 · [Back to the list](#use-cases)

Once `redis-0` to `redis-2` start, the `redis-init` container forms the cluster and exits: `redis-cli --cluster create` on first start, or `cluster meet` to add a recreated node back to an existing cluster.
If it cannot form and a node still holds data, it stops without wiping; if every node is empty it runs cluster reset hard and recreates (docker-compose.platform.yml).

**T** (Trigger) marks the call that starts this use case. The numbers 1, 2, … label the other calls; they are not necessarily the order in which the calls happen. The table below lists the same calls.

![Startup: forming the Redis cluster](platform-architecture-diagrams/startup-redis-cluster.svg)

#### Processing flow

| # | From → To | Title | Port |
|---|---|---|---|
| T | `redis-init` → `redis-0`, `redis-1`, `redis-2` | redis-cli --cluster create or cluster meet | 17000, 17001, 17002 |

- **T.** Has the three Redis nodes form a cluster (--cluster create / cluster meet).

No further calls after the start.

### Sign-up confirmation, password reset and other account emails

- **Starts with:** HTTP request · HTTP :3000 · Platform users → `frontend`
- **Calls after the start:** 4 · [Back to the list](#use-cases)

When a user signs up or asks for a password reset, Better Auth on the `frontend` server calls `/api/auth/email/send` on `rest_server` (`frontend/src/lib/auth/email.ts`).
`rest_server` asks `notification_server` over RPC (`send_email_or_raise`, :8007) to send the email through Postmark (`backend/backend/api/features/auth_email/routes.py`).
Email-change confirmations and other account emails take the same path (`frontend/src/lib/auth/email.ts` lists seven kinds, including `reset_password`, `verify_email`, `change_email`, `set_password` and `sign_in_code`).

**T** (Trigger) marks the call that starts this use case. The numbers 1, 2, … label the other calls; they are not necessarily the order in which the calls happen. The table below lists the same calls.

![Sign-up confirmation, password reset and other account emails](platform-architecture-diagrams/auth-email.svg)

#### Processing flow

| # | From → To | Title | Port |
|---|---|---|---|
| T | Platform users → `frontend` | Account email request | 3000 |
| 1 | `frontend` → `rest_server` | Email request (/api/auth/email/send) | 8006 |
| 2 | `rest_server` → `notification_server` | notification_server (RPC, :8007) | 8007 |
| 3 | `notification_server` → Postmark (email delivery) | Postmark | 443 |
| 4 | `frontend` → `db` | PostgreSQL (verification) | 5432 |

- **T.** One request for an account email (sign-up confirmation, password reset and others).
- **1.** The `frontend` server calls `/api/auth/email/send` on `rest_server`.
- **2.** Calls `send_email_or_raise` on `notification_server` over RPC.
- **3.** Sends the email through Postmark (not sent when `POSTMARK_SERVER_API_TOKEN` is empty).
- **4.** Better Auth writes the verification token to the UserAuthVerification table.

### Cancelling a run

- **Starts with:** HTTP request · HTTP :3000 · Platform users → `frontend`
- **Calls after the start:** 5 · [Back to the list](#use-cases)

When a user stops a running workflow, `rest_server` publishes to `graph_execution_cancel` (FANOUT) in RabbitMQ and every `executor` receives it and stops that run (`backend/backend/executor/utils.py`, `backend/backend/executor/manager.py`).
Cancelling an Otto turn works the same way (`copilot_cancel`).

**T** (Trigger) marks the call that starts this use case. The numbers 1, 2, … label the other calls; they are not necessarily the order in which the calls happen. The table below lists the same calls.

![Cancelling a run](platform-architecture-diagrams/cancel-run.svg)

#### Processing flow

| # | From → To | Title | Port |
|---|---|---|---|
| T | Platform users → `frontend` | Stop button | 3000 |
| 1 | `frontend` → `rest_server` | Cancel endpoint | 8006 |
| 2 | `rest_server` → `rabbitmq` | graph_execution_cancel | 5672 |
| 3 | `rabbitmq` → `executor` | executor | 5672 |
| 4 | `rest_server` → `db` | PostgreSQL | 5432 |
| 5 | `rest_server` → `redis-0`, `redis-1`, `redis-2` | Redis (run events) | 17000, 17001, 17002 |

- **T.** One cancel request.
- **1.** `/api/proxy` relays to the cancel endpoint on `rest_server`.
- **2.** Publishes to `graph_execution_cancel` (FANOUT).
- **3.** Every `executor` receives it and stops the run.
- **4.** Waits up to 15 seconds for the run and its child runs to stop. A run that is still QUEUED or INCOMPLETE (or a child run waiting in REVIEW) is marked TERMINATED here (`backend/backend/executor/utils.py` `stop_graph_execution`).
- **5.** Once the run has stopped, whether `executor` stopped it or `rest_server` marked it TERMINATED, publishes the run event so open browsers update. If it is still running after 15 seconds, the request fails with a timeout error and nothing is published.

### Event notification emails

- **Starts with:** Event · AMQP :5672 · `rest_server` → `rabbitmq`
- **Calls after the start:** 4 · [Back to the list](#use-cases)

When an event such as a store review verdict (`backend/backend/api/features/store/db.py`) or a trial or subscription change (from the Stripe webhook; `backend/backend/notifications/trial.py`, `backend/backend/notifications/lifecycle.py`) happens, `rest_server` publishes to the notifications exchange in RabbitMQ.
`notification_server` consumes it.
For user notices it reads the recipient and preferences through `database_manager`, then sends via Postmark.
Refund notices (`backend/backend/data/credit.py`: a refund request that needs review, or a completed refund or lost dispute) use the same exchange on a separate ops queue and go to internal staff at `refund_notification_email`, not to users; no recipient lookup is made for them.
Reminders before a cancelled trial ends are published instead by `database_manager`, from `scheduler_server`'s hourly `send_trial_last_calls` job (not drawn).
Low-balance notices go through [Sending alert emails](#sending-alert-emails) instead (batched after 10 minutes).

**T** (Trigger) marks the call that starts this use case. The numbers 1, 2, … label the other calls; they are not necessarily the order in which the calls happen. The table below lists the same calls.

![Event notification emails](platform-architecture-diagrams/event-notification.svg)

#### Processing flow

| # | From → To | Title | Port |
|---|---|---|---|
| T | `rest_server` → `rabbitmq` | Notifiable event | 5672 |
| 1 | `rabbitmq` → `notification_server` | notification_server | 5672 |
| 2 | `notification_server` → `database_manager` | database_manager (RPC, :8005) | 8005 |
| 3 | `notification_server` → Postmark (email delivery) | Postmark | 443 |
| 4 | `notification_server` → `redis-0`, `redis-1`, `redis-2` | Redis (daily email limit) | 17000, 17001, 17002 |

- **T.** One notifiable event. Most notices from the Stripe webhook (payment failed, subscription changes, trial notices) are first claimed once in Redis by `rest_server` (`claim_once` in `backend/backend/notifications/lifecycle.py` and `backend/backend/notifications/trial.py`; not drawn). The welcome email is queued as pass work and sent from `notification_server`.
- **1.** `notification_server` consumes the notification queue.
- **2.** Reads recipients and preferences through `database_manager` (user notices only).
- **3.** Sends the email through Postmark.
- **4.** Before sending a product notice such as a review verdict, counts it against the user's daily email limit in Redis and skips it once the limit is reached (`claim_daily_send` in `backend/backend/notifications/dedupe.py`, called from `backend/backend/notifications/notifications.py`). Account and billing notices are not counted.

### Workflow runs started by integration webhooks

- **Starts with:** Webhook · HTTP :8006 · External services called by blocks → `rest_server`
- **Calls after the start:** 6 · [Back to the list](#use-cases)

When an external service such as GitHub posts to a webhook the user set up (`POST /api/integrations/{provider}/webhooks/{webhook_id}/ingress`), `rest_server` creates a workflow run, queues it in RabbitMQ and `executor` runs it (`backend/backend/api/features/integrations/router.py`).
From there it is the same as a normal run.

**T** (Trigger) marks the call that starts this use case. The numbers 1, 2, … label the other calls; they are not necessarily the order in which the calls happen. The table below lists the same calls.

![Workflow runs started by integration webhooks](platform-architecture-diagrams/integration-webhook.svg)

#### Processing flow

| # | From → To | Title | Port |
|---|---|---|---|
| T | External services called by blocks → `rest_server` | Webhook POST from the external service | 8006 |
| 1 | `rest_server` → `rabbitmq` | graph_execution_queue_v2 | 5672 |
| 2 | `rabbitmq` → `executor` | executor | 5672 |
| 3 | `rest_server` → `db` | PostgreSQL (run record) | 5432 |
| 4 | `rest_server` → `redis-0`, `redis-1`, `redis-2` | Redis (webhook and run events) | 17000, 17001, 17002 |
| 5 | `executor` → `clamav` | ClamAV (clamd) | 3310 |
| 6 | `executor` → `workspace-data` | workspace-data volume |  |

- **T.** One webhook delivery.
- **1.** Queues it in `graph_execution_queue_v2`.
- **2.** `executor` takes it and runs the blocks in order.
- **3.** `add_graph_execution` creates the run record via Prisma (`backend/backend/executor/utils.py`).
- **4.** Publishes the webhook event (`publish_webhook_event`) and, after queueing the run, its first (QUEUED) run event.
- **5.** Before a block's file output is stored, streams it to clamd for scanning (`backend/backend/util/workspace.py` `write_file`).
- **6.** Blocks that output files store them in the user's workspace: the `workspace-data` volume when no GCS bucket is configured (GCS otherwise).

## Notes

1. Services that one Compose file reuses from the other with `extends` are listed once, under the file that defines them.
2. `rest_server` and `websocket_server` check sign-in JWTs with keys from `/api/auth/jwks` on `frontend`. This is not drawn.
3. Some paths are not drawn as use cases: the account erasure sweep (`erase_closed_accounts` in `backend/backend/executor/scheduler.py`, off by default), reminders before a cancelled trial ends (`send_trial_last_calls`), and other periodic jobs of `scheduler_server`.
4. `falkordb_data` and `clamav-data` (marked †) are not drawn, since the application code doesn't read or write them directly.
