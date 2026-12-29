import { getBlockDisplayName } from "../../helpers/toolDisplay";
import {
  quoted,
  quotedName,
  strField,
  type ToolInput,
  type ToolMeta,
} from "./toolCatalog.shared";

export const PLATFORM_TOOL_CATALOG: Record<string, ToolMeta> = {
  TodoWrite: {
    category: "todo",
    running: "Updating tasks",
    done: "Updated tasks",
  },
  web_search: {
    category: "web",
    running: "Searching the web for",
    done: "Searched the web for",
    subject: (input, context) => quoted(input, "query", 50, context),
  },
  web_fetch: {
    category: "web",
    running: "Fetching",
    done: "Fetched",
    subject: (input, context) => quoted(input, "url", 60, context),
  },
  browser_navigate: {
    category: "browser",
    running: "Opening",
    done: "Opened",
    subject: (input, context) => quoted(input, "url", 60, context),
  },
  browser_act: {
    category: "browser",
    running: "Using the browser",
    done: "Used the browser",
  },
  browser_screenshot: {
    category: "browser",
    running: "Taking a screenshot",
    done: "Took a screenshot",
  },
  bash_exec: {
    category: "bash",
    running: "Running command",
    done: "Ran command",
    subject: (input, context) => quoted(input, "command", 60, context),
  },
  start_desktop: {
    category: "browser",
    running: "Starting desktop",
    done: "Started desktop",
  },
  desktop_browser: {
    category: "browser",
    running: "Using the desktop browser",
    done: "Used the desktop browser",
  },
  list_workspace_files: {
    category: "file-list",
    running: "Listing workspace files",
    done: "Listed workspace files",
    empty: "none yet",
  },
  read_workspace_file: {
    category: "file-read",
    running: "Reading",
    done: "Read",
    subject: (input, context) =>
      quoted(input, "path", 60, context) ??
      quoted(input, "filename", 60, context),
  },
  write_workspace_file: {
    category: "file-write",
    running: "Writing",
    done: "Wrote",
    subject: (input, context) =>
      quoted(input, "path", 60, context) ??
      quoted(input, "filename", 60, context),
  },
  read_tool_result: {
    category: "file-read",
    running: "Reading the full result",
    done: "Read the full result",
  },
  delete_workspace_file: {
    category: "file-delete",
    running: "Deleting",
    done: "Deleted",
    subject: (input, context) =>
      quoted(input, "path", 60, context) ??
      quoted(input, "filename", 60, context),
  },
  list_schedules: {
    category: "schedule",
    running: "Checking your schedules",
    done: "Checked your schedules",
    empty: "none yet",
  },
  pause_schedule: {
    category: "schedule",
    running: "Pausing schedule",
    done: "Paused schedule",
  },
  resume_schedule: {
    category: "schedule",
    running: "Resuming schedule",
    done: "Resumed schedule",
  },
  list_routines: {
    category: "schedule",
    running: "Checking your routines",
    done: "Checked your routines",
    empty: "none yet",
  },
  read_last_result: {
    category: "schedule",
    running: "Reading the last result",
    done: "Read the last result",
  },
  schedule_routine: {
    category: "schedule",
    running: "Saving routine",
    done: "Saved routine",
    subject: (input, context) => quoted(input, "title", 50, context),
  },
  delete_schedule: {
    category: "schedule",
    running: "Deleting schedule",
    done: "Deleted schedule",
  },
  schedule_followup: {
    category: "schedule",
    running: "Scheduling a follow-up",
    done: "Scheduled a follow-up",
  },
  post_to_chat_platform: {
    category: "chat",
    running: "Posting to",
    done: "Posted to",
    subject: (input, context) => quoted(input, "channel", 50, context),
  },
  edit_chat_platform_message: {
    category: "chat",
    running: "Editing a posted message",
    done: "Edited a posted message",
  },
  list_chat_platform_channels: {
    category: "chat",
    running: "Listing chat channels",
    done: "Listed chat channels",
    empty: "none found",
  },
  list_agent_triggers: {
    category: "trigger",
    running: "Listing workflow triggers",
    done: "Listed workflow triggers",
    empty: "none yet",
  },
  setup_agent_webhook_trigger: {
    category: "trigger",
    running: "Setting up webhook trigger",
    done: "Set up webhook trigger",
  },
  list_presets: {
    category: "preset",
    running: "Listing presets",
    done: "Listed presets",
    empty: "none yet",
  },
  update_preset: {
    category: "preset",
    running: "Updating preset",
    done: "Updated preset",
  },
  delete_preset: {
    category: "preset",
    running: "Deleting preset",
    done: "Deleted preset",
  },
  run_block: {
    category: "block",
    running: "Running block",
    done: "Ran block",
    subject: (_input, context) =>
      quotedName(
        getBlockDisplayName(context.displayName, context.output),
        50,
        context,
      ),
  },
  find_capability: {
    category: "block",
    running: "Searching capabilities for",
    done: "Searched capabilities for",
    subject: (input, context) => quoted(input, "query", 50, context),
  },
  describe_capability: {
    category: "block",
    running: "Reading capability",
    done: "Read capability",
    subject: (input, context) => quotedName(strField(input, "id"), 50, context),
  },
  run_capability: {
    category: "block",
    running: "Running",
    done: "Ran",
    subject: (input, context) =>
      quotedName(
        getBlockDisplayName(context.displayName, context.output) ??
          strField(input, "id"),
        50,
        context,
      ),
  },
  resume_capability: {
    category: "block",
    running: "Resuming",
    done: "Resumed",
    subject: (_input, context) =>
      quotedName(
        getBlockDisplayName(context.displayName, context.output),
        50,
        context,
      ),
  },
  schedule_agent: {
    category: "agent",
    running: "Scheduling workflow",
    done: "Scheduled workflow",
  },
  continue_run_block: {
    category: "block",
    running: "Continuing block run",
    done: "Continued block run",
    subject: (_input, context) =>
      quotedName(
        getBlockDisplayName(context.displayName, context.output),
        50,
        context,
      ),
  },
  run_mcp_tool: {
    category: "mcp",
    running: "Running MCP tool",
    done: "Ran MCP tool",
    subject: (input, context) => quoted(input, "tool_name", 50, context),
  },
  get_mcp_guide: {
    category: "docs",
    running: "Reading the MCP guide",
    done: "Read the MCP guide",
  },
  search_docs: {
    category: "docs",
    running: "Searching docs for",
    done: "Searched docs for",
    subject: (input, context) => quoted(input, "query", 50, context),
  },
  get_doc_page: {
    category: "docs",
    running: "Reading doc page",
    done: "Read doc page",
    subject: (input) => strField(input, "path"),
  },
  store_skill: {
    category: "skill",
    running: "Saving skill",
    done: "Saved skill",
    subject: (input, context) => quoted(input, "name", 50, context),
  },
  read_skill: {
    category: "skill",
    running: "Reading skill",
    done: "Read skill",
    subject: (input, context) => quoted(input, "name", 50, context),
  },
  delete_skill: {
    category: "skill",
    running: "Deleting skill",
    done: "Deleted skill",
    subject: (input, context) => quoted(input, "name", 50, context),
  },
  list_skills: {
    category: "skill",
    running: "Listing skills",
    done: "Listed skills",
    empty: "none yet",
  },
  connect_integration: {
    category: "integration",
    running: "Connecting",
    done: "Connected",
    declined: "Didn't connect",
    subject: (input) => strField(input, "provider"),
  },
  search_feature_requests: {
    category: "feature",
    running: "Searching feature requests for",
    done: "Searched feature requests for",
    subject: (input, context) => quoted(input, "query", 50, context),
  },
  create_feature_request: {
    category: "feature",
    running: "Filing feature request",
    done: "Filed feature request",
    subject: (input, context) => quoted(input, "title", 50, context),
  },
  get_platform_info: {
    category: "info",
    running: "Checking platform info",
    done: "Checked platform info",
  },
  render_ui: {
    category: "info",
    running: "Preparing your answer",
    done: "Showed your answer",
  },
  request_work_check: {
    category: "question",
    running: "Asking how the task went",
    done: "Asked how the task went",
  },
  flag_mistake: {
    category: "info",
    running: "Flagging a mistake",
    done: "Flagged a mistake",
  },
  ask_question: {
    category: "question",
    running: "Asking you a question",
    done: "Asked you a question",
    subject: (input, context) => {
      const direct = quoted(input, "question", 60, context);
      if (direct) return direct;
      const first = Array.isArray(input.questions)
        ? (input.questions as unknown[])[0]
        : null;
      return first && typeof first === "object"
        ? quoted(first as ToolInput, "question", 60, context)
        : null;
    },
  },
  end_interview: {
    category: "team",
    running: "Wrapping up",
    done: "Wrapped up",
  },
};
