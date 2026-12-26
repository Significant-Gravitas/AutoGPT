# Built-in Components

This page lists all [🧩 Components](components.md) and [⚙️ Protocols](protocols.md) they implement that are natively provided. They are used by the AutoGPT agent.
Some components have additional configuration options listed in the table, see [Component configuration](components.md#component-configuration) to learn more.

{% hint style="info" %}
If a configuration field uses environment variable, it still can be passed using configuration model. **Value from the configuration takes precedence over env var!** Env var will be only applied if value in the configuration is not set.
{% endhint %}

## `SystemComponent`

Essential component to allow an agent to finish.

### DirectiveProvider

- Constraints, a resource and best practices for the agent

### MessageProvider

- Current time and date

### CommandProvider

- `finish` used when task is completed

## `UserInteractionComponent`

Adds ability to interact with user in CLI. The AutoGPT agent adds it only when `NONINTERACTIVE_MODE` is off.

### CommandProvider

- `ask_user` used to ask user for input
- `ask_yes_no` used to ask user a yes/no question
- `ask_choice` used to let user choose from multiple options

## `FileManagerComponent`

Adds ability to read and write persistent files to local storage, Google Cloud Storage or Amazon's S3.
Necessary for saving and loading agent's state (preserving session).

### `FileManagerConfiguration`

| Config variable  | Details                                | Type  | Default                                |
| ---------------- | -------------------------------------- | ----- | -------------------------------------- |
| `storage_path`   | Path to agent files, e.g. state        | `str` | `.autogpt/agents/{agent_id}/`\*        |
| `workspace_path` | Path to files that agent has access to | `str` | `.`\*                                  |

\* This option is set dynamically during component construction as opposed to by default inside the configuration model, `{agent_id}` is replaced with the agent's unique identifier. With `serve`, the paths are `agents/{agent_id}/` and `agents/{agent_id}/workspace`, inside the workspace's `.autogpt` folder.

### DirectiveProvider

- Resource information that it's possible to read and write files

### CommandProvider

- `read_file` used to read file
- `write_file` used to write file
- `list_folder` lists all files in a folder
- `append_to_file` appends content to a file
- `copy_file` copies a file or folder
- `move_file` moves or renames a file or folder
- `delete_file` deletes a file
- `search_in_files` searches files for a pattern
- `get_file_info` returns the size, modification time and type of a file

## `CodeExecutorComponent`

Lets the agent execute non-interactive Shell commands and Python code. Python execution works only if Docker is available.

### `CodeExecutorConfiguration`

| Config variable          | Details                                              | Type                        | Default                  |
| ------------------------ | ---------------------------------------------------- | --------------------------- | ------------------------ |
| `execute_local_commands` | Enable shell command execution                       | `bool`                      | `False`                  |
| `shell_command_control`  | Controls which list is used                          | `"allowlist" \| "denylist"` | `"allowlist"`            |
| `shell_allowlist`        | List of allowed shell commands                       | `List[str]`                 | `[]`                     |
| `shell_denylist`         | List of prohibited shell commands                    | `List[str]`                 | `[]`                     |
| `docker_container_name`  | Name of the Docker container used for code execution | `str`                       | `"{agent_id}_sandbox"`\* |

\* Set by the AutoGPT agent; `{agent_id}` is replaced with the agent's unique identifier.

All shell command configurations are expected to be for convenience only. This component is not secure and should not be used in production environments. It is recommended to use more appropriate sandboxing.

### CommandProvider

- `execute_shell` execute shell command
- `execute_shell_popen` execute shell command with popen
- `execute_python_code` execute Python code
- `execute_python_file` execute Python file

## `ActionHistoryComponent`

Keeps track of agent's actions and their outcomes. Provides their summary to the prompt.

### `ActionHistoryConfiguration`

| Config variable        | Details                                                 | Type        | Default             |
| ---------------------- | ------------------------------------------------------- | ----------- | ------------------- |
| `llm_name`             | Name of the llm model used to compress the history      | `ModelName` | `"gpt-6-luna"`\*    |
| `max_tokens`           | Maximum number of tokens to use for the history summary | `int`       | `1024`\*            |
| `spacy_language_model` | Language model used for summary chunking using spacy    | `str`       | `"en_core_web_sm"`  |
| `full_message_count`   | Number of cycles to include unsummarized in the prompt  | `int`       | `4`                 |
| `enable_compression`   | Summarize older cycles with the llm                     | `bool`      | `True`              |

\* The AutoGPT agent sets `llm_name` to `FAST_LLM` and `max_tokens` to the agent's prompt token limit.

### MessageProvider

- Agent's progress summary

### AfterParse

- Register agent's action

### AfterExecute

- Saves the agent's action result in the history

## `GitOperationsComponent`

Adds ability to interact with git repositories and GitHub.

### `GitOperationsConfiguration`

| Config variable   | Details                                   | Type  | Default |
| ----------------- | ----------------------------------------- | ----- | ------- |
| `github_username` | GitHub username, *ENV:* `GITHUB_USERNAME` | `str` | `None`  |
| `github_api_key`  | GitHub API key, *ENV:* `GITHUB_API_KEY`   | `str` | `None`  |

### CommandProvider

- `clone_repository` used to clone a git repository, requires `github_username` and `github_api_key`
- `git_status` shows the working tree status
- `git_add` stages files for commit
- `git_commit` commits staged changes
- `git_push` pushes commits to a remote repository
- `git_pull` pulls changes from a remote repository
- `git_diff` shows changes between commits, the working tree, etc.
- `git_branch` lists, creates or deletes branches
- `git_checkout` switches branches or restores working tree files
- `git_log` shows commit logs

## `ImageGeneratorComponent`

Adds ability to generate images using various providers.

### Hugging Face

To use text-to-image models from Hugging Face, you need a Hugging Face API token.
Link to the appropriate settings page: [Hugging Face > Settings > Tokens](https://huggingface.co/settings/tokens)
Give it the permission to make calls to Inference Providers.

To use the default model, you also have to accept its license on [its page](https://huggingface.co/stabilityai/stable-diffusion-3-medium-diffusers).

### Stable Diffusion WebUI

It is possible to use your own self-hosted Stable Diffusion WebUI with AutoGPT. **Make sure you are running WebUI with `--api` enabled.**

### `ImageGeneratorConfiguration`

| Config variable           | Details                                                       | Type                                    | Default                           |
| ------------------------- | ------------------------------------------------------------- | --------------------------------------- | --------------------------------- |
| `image_provider`          | Image generation provider                                     | `"dalle" \| "huggingface" \| "sdwebui"` | `"dalle"`                         |
| `dalle_model`             | OpenAI image model used with `dalle`                          | `str`                                   | `"gpt-image-2.6-flare"`           |
| `huggingface_image_model` | Hugging Face image model, see [available models](https://huggingface.co/models?pipeline_tag=text-to-image&inference_provider=hf-inference) | `str` | `"stabilityai/stable-diffusion-3-medium-diffusers"` |
| `huggingface_api_token`   | Hugging Face API token, *ENV:* `HUGGINGFACE_API_TOKEN`        | `str`                                   | `None`                            |
| `sd_webui_url`            | URL to self-hosted Stable Diffusion WebUI                     | `str`                                   | `"http://localhost:7860"`         |
| `sd_webui_auth`           | Basic auth for Stable Diffusion WebUI, *ENV:* `SD_WEBUI_AUTH` | `str` of format `{username}:{password}` | `None`                            |

### CommandProvider

- `generate_image` used to generate an image given a prompt, available when `HUGGINGFACE_API_TOKEN` or `SD_WEBUI_AUTH` is set, or `image_provider` is `sdwebui`

## `WebSearchComponent`

Allows agent to search the web with Tavily, Serper or DDGS. API keys aren't required for DDGS. [Instructions how to set up search API keys](../../setup/configuration/search.md)

### `WebSearchConfiguration`

| Config variable           | Details                                                                  | Type                                       | Default      |
| ------------------------- | ------------------------------------------------------------------------ | ------------------------------------------ | ------------ |
| `tavily_api_key`          | Tavily API key, *ENV:* `TAVILY_API_KEY`                                  | `str`                                      | `None`       |
| `tavily_search_depth`     | Depth of Tavily searches                                                 | `"basic" \| "advanced"`                    | `"basic"`    |
| `tavily_include_answer`   | Include Tavily's generated answer in the results                         | `bool`                                     | `True`       |
| `serper_api_key`          | Serper API key, *ENV:* `SERPER_API_KEY`                                  | `str`                                      | `None`       |
| `ddgs_backend`            | Search engine used by DDGS                                               | `"auto" \| "duckduckgo" \| "bing" \| "brave" \| "google" \| "mojeek" \| "yahoo" \| "yandex" \| "wikipedia"` | `"auto"` |
| `ddgs_region`             | Region of DDGS results                                                   | `str`                                      | `"us-en"`    |
| `ddgs_safesearch`         | DDGS safe search setting                                                 | `"on" \| "moderate" \| "off"`              | `"moderate"` |
| `default_provider`        | Search provider; `"auto"` uses Tavily, then Serper, then DDGS            | `"auto" \| "tavily" \| "serper" \| "ddgs"` | `"auto"`     |
| `duckduckgo_max_attempts` | Maximum number of DDGS search engines to try                             | `int`                                      | `3`          |

### DirectiveProvider

- Resource information that it's possible to search the web

### CommandProvider

- `web_search` used to search the web
- `search_and_extract` used to search the web and extract the full content of the results, requires `tavily_api_key`

## `WebPlaywrightComponent`

Allows agent to read websites using Playwright.

### `WebPlaywrightConfiguration`

| Config variable               | Details                                          | Type                                   | Default                                                                                                                       |
| ----------------------------- | ------------------------------------------------ | -------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------- |
| `llm_name`                    | Name of the llm model used to read websites      | `ModelName`                            | `"gpt-6-luna"`\*                                                                                                              |
| `browser_type`                | Browser used by Playwright                       | `"chromium" \| "firefox" \| "webkit"`  | `"chromium"`                                                                                                                  |
| `headless`                    | Run browser in headless mode                     | `bool`                                 | `True`                                                                                                                        |
| `user_agent`                  | User agent used by the browser                   | `str`                                  | `"Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"` |
| `browse_spacy_language_model` | Spacy language model used for chunking text      | `str`                                  | `"en_core_web_sm"`                                                                                                            |
| `page_load_timeout`           | Page load timeout in milliseconds                | `int`                                  | `30000`                                                                                                                       |
| `max_content_length`          | Maximum length of the page content               | `int`                                  | `100000`                                                                                                                      |
| `browserless_token`           | Browserless token, *ENV:* `BROWSERLESS_TOKEN`    | `str`                                  | `None`                                                                                                                        |
| `use_cloud_fallback`          | Use Browserless when the local browser fails     | `bool`                                 | `True`                                                                                                                        |
| `proxy`                       | Http proxy to use with Playwright                | `str`                                  | `None`                                                                                                                        |
| `block_resources`             | Block images, fonts and media when loading pages | `bool`                                 | `True`                                                                                                                        |

\* The AutoGPT agent sets `llm_name` to `FAST_LLM`.

### DirectiveProvider

- Resource information that it's possible to read websites

### CommandProvider

- `read_webpage` used to read a specific url and look for specific topics or answer a question
- `take_screenshot` used to take a screenshot of a web page
- `click_element` used to click an element on a web page
- `fill_form` used to fill in form fields on a web page

## `ContextComponent`

Adds ability to keep up-to-date file and folder content in the prompt.

### MessageProvider

- Content of elements in the context

### CommandProvider

- `open_file` used to open a file into context
- `open_folder` used to open a folder into context
- `close_context_item` remove an item from the context

## `TodoComponent`

Keeps a todo list for tasks with multiple steps.

### `TodoConfiguration`

| Config variable  | Details                                         | Type  | Default |
| ---------------- | ----------------------------------------------- | ----- | ------- |
| `max_items`      | Maximum number of todo items                    | `int` | `50`    |
| `show_in_prompt` | Show the todo list in the prompt                | `bool`| `True`  |
| `decompose_model`| Model used to break down a todo item into steps | `str` | `None`, which uses `SMART_LLM` |

### DirectiveProvider

- Resource information and best practices for keeping a todo list

### MessageProvider

- The current todo list

### CommandProvider

- `todo_add` adds a todo item
- `todo_set_status` updates the status of a todo item
- `todo_update` updates the fields of a todo item
- `todo_delete` deletes a todo item
- `todo_bulk_add` adds multiple todo items
- `todo_reorder` reorders the todo items
- `todo_read` returns the todo list
- `todo_clear` clears the todo list
- `todo_decompose` breaks down a todo item into steps with the smart llm

## `ArchiveHandlerComponent`

Adds ability to create, extract and list zip and tar archives.

### `ArchiveHandlerConfiguration`

| Config variable      | Details                                       | Type  | Default     |
| -------------------- | --------------------------------------------- | ----- | ----------- |
| `max_archive_size`   | Maximum archive size in bytes                 | `int` | `104857600` |
| `max_extracted_size` | Maximum size of extracted files in bytes      | `int` | `524288000` |

### DirectiveProvider

- Resource information that it's possible to create and extract archives

### CommandProvider

- `create_archive` creates a zip or tar archive
- `extract_archive` extracts files from an archive
- `list_archive` lists the contents of an archive

## `ClipboardComponent`

Adds an in-memory clipboard to store values between commands.

### `ClipboardConfiguration`

| Config variable  | Details                             | Type  | Default   |
| ---------------- | ----------------------------------- | ----- | --------- |
| `max_items`      | Maximum number of stored values     | `int` | `100`     |
| `max_value_size` | Maximum size of a value in bytes    | `int` | `1048576` |

### DirectiveProvider

- Resource information that it's possible to store temporary data

### CommandProvider

- `clipboard_copy` stores a value under a key
- `clipboard_paste` returns the value stored under a key
- `clipboard_list` lists the stored keys
- `clipboard_clear` clears one or all stored values

## `DataProcessorComponent`

Adds ability to parse, transform and query JSON and CSV data.

### `DataProcessorConfiguration`

| Config variable | Details                           | Type  | Default |
| --------------- | --------------------------------- | ----- | ------- |
| `max_csv_rows`  | Maximum number of CSV rows to read | `int` | `10000` |

### DirectiveProvider

- Resource information that it's possible to parse and manipulate JSON and CSV data

### CommandProvider

- `parse_json` parses and validates a JSON string
- `format_json` formats JSON with indentation
- `query_json` queries JSON data with a dot-notation path
- `parse_csv` parses a CSV string into a JSON array
- `filter_csv` filters CSV rows by a column condition
- `aggregate_csv` aggregates the data in a CSV column

## `HTTPClientComponent`

Adds ability to make HTTP requests.

### `HTTPClientConfiguration`

| Config variable     | Details                                                     | Type        | Default                    |
| ------------------- | ----------------------------------------------------------- | ----------- | -------------------------- |
| `default_timeout`   | Request timeout in seconds                                  | `int`       | `30`                       |
| `allowed_domains`   | Domains the agent may send requests to, all if empty        | `List[str]` | `[]`                       |
| `user_agent`        | User agent sent with requests                               | `str`       | `"AutoGPT-HTTPClient/1.0"` |
| `max_response_size` | Maximum response size in bytes                              | `int`       | `1048576`                  |

### DirectiveProvider

- Resource information that it's possible to make HTTP requests

### CommandProvider

- `http_get` makes a GET request
- `http_post` makes a POST request
- `http_put` makes a PUT request
- `http_delete` makes a DELETE request

## `MathUtilsComponent`

Adds ability to do math calculations and statistics.

### DirectiveProvider

- Resource information that it's possible to do math calculations and statistics

### CommandProvider

- `calculate` evaluates a math expression
- `statistics` calculates statistics of a list of numbers
- `convert_units` converts between units of measurement

## `TextUtilsComponent`

Adds ability to manipulate text with regular expressions and encodings.

### `TextUtilsConfiguration`

| Config variable   | Details                                | Type  | Default  |
| ----------------- | -------------------------------------- | ----- | -------- |
| `max_text_length` | Maximum length of the text to process  | `int` | `100000` |
| `max_matches`     | Maximum number of regex matches        | `int` | `1000`   |

### DirectiveProvider

- Resource information that it's possible to manipulate text

### CommandProvider

- `regex_search` searches text with a regular expression
- `regex_replace` replaces text that matches a regular expression
- `encode_text` encodes text (base64, url, html or hex)
- `decode_text` decodes text (base64, url, html or hex)
- `format_template` fills `{variable}` placeholders in a template

## `WatchdogComponent`

Watches if agent is looping and switches to smart mode if necessary.

### AfterParse

- Investigates what happened and switches to smart mode if necessary

## `PlatformBlocksComponent`

Lets the agent use blocks and agents of the [AutoGPT Platform](https://agpt.co/docs/platform) through its API. Its commands are available when a Platform API key is set.

### `PlatformBlocksConfig`

| Config variable | Details                                          | Type  | Default                    |
| --------------- | ------------------------------------------------ | ----- | -------------------------- |
| `enabled`       | Enable the component, *ENV:* `PLATFORM_BLOCKS_ENABLED` | `bool` | `True`              |
| `platform_url`  | URL of the Platform API, *ENV:* `PLATFORM_URL`   | `str` | `"https://backend.agpt.co"` |
| `api_key`       | Platform API key, *ENV:* `PLATFORM_API_KEY`      | `str` | `None`                     |
| `timeout`       | Request timeout in seconds, *ENV:* `PLATFORM_TIMEOUT` | `int` | `60`                  |

### DirectiveProvider

- Resource information that it's possible to use Platform blocks and agents

### CommandProvider

- `search_blocks` searches the Platform's blocks
- `execute_block` runs a block
- `find_agent` searches the Platform marketplace for agents
- `run_agent` runs a marketplace agent
- `get_agent_result` returns the result of an agent run

## `SkillComponent`

Lets the agent load skills: folders with a `SKILL.md` file, in `.autogpt/skills` in the workspace or in your home folder.

### `SkillConfiguration`

| Config variable     | Details                              | Type         | Default                                              |
| ------------------- | ------------------------------------ | ------------ | ---------------------------------------------------- |
| `skill_directories` | Folders to load skills from          | `List[Path]` | `.autogpt/skills` in the workspace and home folder   |
| `max_loaded_skills` | Maximum number of skills loaded at once | `int`     | `5`                                                  |

### DirectiveProvider

- Resource information and best practices for using skills

### MessageProvider

- The list of available skills and the content of the loaded skills

### CommandProvider

- `list_skills` lists the available skills
- `load_skill` loads a skill into the prompt
- `unload_skill` removes a loaded skill from the prompt
- `read_skill_file` reads a file of a loaded skill
