import type { ToolUIPart } from "ai";
import {
  type SubWorkKind,
  subWorkLine,
  subWorkPhase,
  subWorkTitle,
} from "./subWorkWords";

/* ------------------------------------------------------------------ */
/*  Sub-agent tool name constants                                      */
/* ------------------------------------------------------------------ */

export const TOOL_AGENT = "Agent";
export const TOOL_TASK = "Task";
export const TOOL_TASK_OUTPUT = "TaskOutput";

/* ------------------------------------------------------------------ */
/*  Tool name helpers                                                  */
/* ------------------------------------------------------------------ */

export function extractToolName(part: ToolUIPart): string {
  return part.type.replace(/^tool-/, "");
}

// Specific-case labels for tools whose auto-formatted name reads awkwardly
// alongside a "Running …" prefix (e.g. avoid "Running Run sub session").
const TOOL_DISPLAY_NAMES: Record<string, string> = {
  run_sub_session: "Subtask",
  get_sub_session_result: "Subtask result",
  delegate_to_expert: "Teammate delegation",
  handoff_to_expert: "Teammate hand-off",
  hire_expert: "Expert hire preview",
  raise_expert: "Expert raise preview",
  update_expert: "Expert update",
  confirm_expert_change: "Expert change confirmation",
  run_agent: "Workflow",
  view_agent_output: "Workflow output",
  run_block: "Action",
  run_mcp_tool: "MCP tool",
  find_capability: "Capability search",
  describe_capability: "Capability details",
  run_capability: "Action",
  resume_capability: "Resumed action",
  get_agent_building_guide: "Workflow building guide",
  // Named for what a person sees: humanized, these would say agent or graph.
  [TOOL_AGENT]: "Subtasks",
  create_agent: "Workflow creation",
  customize_agent: "Workflow customization",
  edit_agent: "Workflow edit",
  validate_agent_graph: "Workflow check",
  fix_agent_graph: "Workflow fix",
  enter_agent_building_mode: "Building mode",
  find_agent: "Workflow search",
  find_library_agent: "Library search",
  list_agent_triggers: "Workflow triggers",
  setup_agent_webhook_trigger: "Workflow trigger setup",
  move_agents_to_folder: "Folder move",
};

/** A part of the task: one that starts it, or one that reads its result. */
export function subWorkKind(toolName: string): SubWorkKind | null {
  switch (toolName) {
    case "run_sub_session":
    case TOOL_AGENT:
    case TOOL_TASK:
      return "start";
    case "get_sub_session_result":
    case TOOL_TASK_OUTPUT:
      return "result";
    default:
      return null;
  }
}

export function formatToolName(name: string): string {
  const override = TOOL_DISPLAY_NAMES[name];
  if (override) return override;
  // Drop a redundant "run_" prefix so "Running Run agent" → "Running agent".
  const stripped = name.startsWith("run_") ? name.slice(4) : name;
  return stripped.replace(/_/g, " ").replace(/^\w/, (c) => c.toUpperCase());
}

/* ------------------------------------------------------------------ */
/*  Tool categorization                                                */
/* ------------------------------------------------------------------ */

export type ToolCategory =
  | "bash"
  | "web"
  | "browser"
  | "file-read"
  | "file-write"
  | "file-delete"
  | "file-list"
  | "search"
  | "edit"
  | "todo"
  | "compaction"
  | "agent"
  | "other";

export function getToolCategory(toolName: string): ToolCategory {
  switch (toolName) {
    case "bash_exec":
      return "bash";
    case "web_fetch":
    case "web_search":
    case "WebSearch":
    case "WebFetch":
      return "web";
    case "browser_navigate":
    case "browser_act":
    case "browser_screenshot":
    case "desktop_browser":
      return "browser";
    case "read_workspace_file":
    case "read_file":
    case "Read":
      return "file-read";
    case "write_workspace_file":
    case "write_file":
    case "Write":
      return "file-write";
    case "delete_workspace_file":
      return "file-delete";
    case "list_workspace_files":
    case "glob":
    case "Glob":
      return "file-list";
    case "grep":
    case "Grep":
      return "search";
    case "edit_file":
    case "Edit":
      return "edit";
    case "TodoWrite":
      return "todo";
    case "context_compaction":
      return "compaction";
    case TOOL_AGENT:
    case TOOL_TASK:
    case TOOL_TASK_OUTPUT:
      return "agent";
    default:
      return "other";
  }
}

/* ------------------------------------------------------------------ */
/*  Input summary                                                      */
/* ------------------------------------------------------------------ */

function getInputSummary(toolName: string, input: unknown): string | null {
  if (!input || typeof input !== "object") return null;
  const inp = input as Record<string, unknown>;

  switch (toolName) {
    case "bash_exec":
      return typeof inp.command === "string" ? inp.command : null;
    case "web_fetch":
    case "WebFetch":
      return typeof inp.url === "string" ? inp.url : null;
    case "web_search":
    case "WebSearch":
      return typeof inp.query === "string" ? inp.query : null;
    case "browser_navigate":
      return typeof inp.url === "string" ? inp.url : null;
    case "browser_act":
      if (typeof inp.action !== "string") return null;
      return typeof inp.target === "string"
        ? `${inp.action} ${inp.target}`
        : inp.action;
    case "browser_screenshot":
      return null;
    case "read_workspace_file":
    case "read_file":
    case "Read":
      return (
        (typeof inp.file_path === "string" ? inp.file_path : null) ??
        (typeof inp.path === "string" ? inp.path : null)
      );
    case "write_workspace_file":
    case "write_file":
    case "Write":
      return (
        (typeof inp.file_path === "string" ? inp.file_path : null) ??
        (typeof inp.path === "string" ? inp.path : null)
      );
    case "delete_workspace_file":
      return typeof inp.file_path === "string" ? inp.file_path : null;
    case "glob":
    case "Glob":
      return typeof inp.pattern === "string" ? inp.pattern : null;
    case "grep":
    case "Grep":
      return typeof inp.pattern === "string" ? inp.pattern : null;
    case "edit_file":
    case "Edit":
      return typeof inp.file_path === "string" ? inp.file_path : null;
    case "TodoWrite": {
      const todos = Array.isArray(inp.todos) ? inp.todos : [];
      const active = todos.find(
        (t: unknown) =>
          t !== null &&
          typeof t === "object" &&
          (t as Record<string, unknown>).status === "in_progress",
      ) as Record<string, unknown> | undefined;
      if (active && typeof active.activeForm === "string")
        return active.activeForm;
      if (active && typeof active.content === "string") return active.content;
      return null;
    }
    case TOOL_AGENT:
    case TOOL_TASK:
      return typeof inp.description === "string"
        ? inp.description
        : typeof inp.prompt === "string"
          ? inp.prompt
          : null;
    case TOOL_TASK_OUTPUT:
      return typeof inp.agentId === "string" ? inp.agentId : null;
    default:
      return null;
  }
}

// A pasted script can run to thousands of lines; the hover shows the start.
export const MAX_HOVER_CHARS = 2000;

export function truncate(text: string, maxLen: number): string {
  if (text.length <= maxLen) return text;
  // An emoji takes two characters; leave it out rather than keep half of it.
  const splitsPair = /[\uD800-\uDBFF]/.test(text.charAt(maxLen - 1));
  return text.slice(0, splitsPair ? maxLen - 1 : maxLen).trimEnd() + "\u2026";
}

/** *text* cut for the hover, ellipsis included, so it never passes the cap. */
export function truncateForHover(text: string): string {
  if (text.length <= MAX_HOVER_CHARS) return text;
  return truncate(text, MAX_HOVER_CHARS - 1);
}

const STRIPPABLE_EXTENSIONS =
  /\.(md|csv|json|txt|yaml|yml|xml|html|js|ts|py|sh|toml|cfg|ini|log|pdf|png|jpg|jpeg|gif|svg|mp4|mp3|wav|zip|tar|gz)$/i;

export function humanizeFileName(filePath: string): string {
  const fileName = filePath.split("/").pop() ?? filePath;
  const stem = fileName.replace(STRIPPABLE_EXTENSIONS, "");
  const words = stem
    .replace(/[_-]/g, " ")
    .split(/\s+/)
    .filter(Boolean)
    .map((w) => {
      if (w === w.toUpperCase()) return w;
      return w.charAt(0).toUpperCase() + w.slice(1).toLowerCase();
    });
  return `"${words.join(" ")}"`;
}

/* ------------------------------------------------------------------ */
/*  Animation text                                                     */
/* ------------------------------------------------------------------ */

// web_search accepts a ``deep`` arg that dispatches to a multi-step
// research model; render a distinct verb ("Researching"/"Researched"/
// "Research failed") so users know the call takes longer.
function _desktopBrowserStopped(part: ToolUIPart): boolean {
  let output: unknown = part.output;
  if (typeof output === "string") {
    try {
      output = JSON.parse(output);
    } catch {
      return false;
    }
  }
  // A refused or busy call is an ErrorResponse: nothing in it ran.
  if ((output as { type?: unknown } | undefined)?.type === "error") return true;
  const receipts = (output as { receipts?: unknown } | undefined)?.receipts;
  return (
    Array.isArray(receipts) &&
    receipts.some(
      (r) => (r as { status?: unknown } | null)?.status !== "completed",
    )
  );
}

function _isDeepWebSearch(part: ToolUIPart): boolean {
  const input = part.input as Record<string, unknown> | undefined;
  return input?.deep === true;
}

export function getAnimationText(
  part: ToolUIPart,
  category: ToolCategory,
  {
    tasksOn = false,
    // The inline line is cut to 60 characters; pass Infinity for the whole
    // text (the hover shows it).
    summaryLimit = 60,
  }: { tasksOn?: boolean; summaryLimit?: number } = {},
): string {
  const toolName = extractToolName(part);
  const subWork = tasksOn ? subWorkKind(toolName) : null;
  if (subWork) {
    const phase = subWorkPhase(subWork, part.state, part.output);
    return subWorkLine(subWork, phase, subWorkTitle(part.input));
  }
  const summary = getInputSummary(toolName, part.input);
  const shortSummary = summary ? truncate(summary, summaryLimit) : null;

  switch (part.state) {
    case "input-streaming":
    case "input-available": {
      switch (category) {
        case "bash":
          return shortSummary
            ? `Running: ${shortSummary}`
            : "Running command\u2026";
        case "web":
          if (toolName === "WebSearch" || toolName === "web_search") {
            const deep = _isDeepWebSearch(part);
            const verb = deep ? "Researching" : "Searching";
            return shortSummary
              ? `${verb} "${shortSummary}"`
              : `${verb} the web\u2026`;
          }
          return shortSummary
            ? `Fetching ${shortSummary}`
            : "Fetching web content\u2026";
        case "browser":
          if (toolName === "browser_screenshot")
            return "Taking screenshot\u2026";
          return shortSummary
            ? `Browsing ${shortSummary}`
            : "Interacting with browser\u2026";
        case "file-read":
          return summary
            ? `Reading ${humanizeFileName(summary)}`
            : "Reading file\u2026";
        case "file-write":
          return summary
            ? `Writing ${humanizeFileName(summary)}`
            : "Writing file\u2026";
        case "file-delete":
          return summary
            ? `Deleting ${humanizeFileName(summary)}`
            : "Deleting file\u2026";
        case "file-list":
          return shortSummary
            ? `Listing ${shortSummary}`
            : "Listing files\u2026";
        case "search":
          return shortSummary
            ? `Searching for "${shortSummary}"`
            : "Searching\u2026";
        case "edit":
          return summary
            ? `Editing ${humanizeFileName(summary)}`
            : "Editing file\u2026";
        case "todo":
          return shortSummary ? `${shortSummary}` : "Updating task list\u2026";
        case "compaction":
          return "Summarizing earlier messages\u2026";
        case "agent":
          if (toolName === TOOL_TASK_OUTPUT)
            return shortSummary
              ? `Checking subtask ${shortSummary}\u2026`
              : "Checking subtask result\u2026";
          return shortSummary
            ? `Running subtask: ${shortSummary}`
            : "Starting subtask\u2026";
        default:
          return `Running ${formatToolName(toolName)}\u2026`;
      }
    }
    case "output-available": {
      switch (category) {
        case "bash":
          // Subtitle always shows WHAT ran. The accordion title + description
          // carry HOW it ended (exit code / "timed out"), so repeating the
          // exit status here would just double up.
          return shortSummary ? `Ran: ${shortSummary}` : "Command completed";
        case "web":
          if (toolName === "WebSearch" || toolName === "web_search") {
            const deep = _isDeepWebSearch(part);
            const verb = deep ? "Researched" : "Searched";
            const completed = deep
              ? "Web research completed"
              : "Web search completed";
            return shortSummary ? `${verb} "${shortSummary}"` : completed;
          }
          return shortSummary
            ? `Fetched ${shortSummary}`
            : "Fetched web content";
        case "browser":
          if (toolName === "browser_screenshot") return "Screenshot captured";
          if (toolName === "desktop_browser" && _desktopBrowserStopped(part))
            return "Browser action stopped";
          return shortSummary
            ? `Browsed ${shortSummary}`
            : "Browser action completed";
        case "file-read":
          return summary
            ? `Read ${humanizeFileName(summary)}`
            : "File read completed";
        case "file-write":
          return summary
            ? `Wrote ${humanizeFileName(summary)}`
            : "File written";
        case "file-delete":
          return summary
            ? `Deleted ${humanizeFileName(summary)}`
            : "File deleted";
        case "file-list":
          return "Listed files";
        case "search":
          return shortSummary
            ? `Searched for "${shortSummary}"`
            : "Search completed";
        case "edit":
          return summary
            ? `Edited ${humanizeFileName(summary)}`
            : "Edited a file";
        case "todo":
          return "Updated task list";
        case "compaction":
          return "Earlier messages were summarized";
        case "agent": {
          if (toolName === TOOL_TASK_OUTPUT) {
            const taskOut =
              part.output && typeof part.output === "object"
                ? (part.output as Record<string, unknown>)
                : null;
            if (taskOut?.retrieval_status === "timeout")
              return "Subtask still running\u2026";
            return "Subtask result received";
          }
          const agentOut =
            part.output && typeof part.output === "object"
              ? (part.output as Record<string, unknown>)
              : null;
          if (agentOut?.isAsync || agentOut?.status === "async_launched")
            return shortSummary
              ? `Subtask started (background): ${shortSummary}`
              : "Subtask started in background";
          return shortSummary
            ? `Subtask completed: ${shortSummary}`
            : "Subtask completed";
        }
        default:
          return `${formatToolName(toolName)} completed`;
      }
    }
    case "output-error": {
      switch (category) {
        case "bash":
          return "Command failed";
        case "web":
          if (toolName === "WebSearch" || toolName === "web_search") {
            return _isDeepWebSearch(part) ? "Research failed" : "Search failed";
          }
          return "Fetch failed";
        case "browser":
          return "Browser action failed";
        case "file-read":
          return "Failed while reading the file";
        case "file-write":
          return "Failed while writing the file";
        case "file-delete":
          return "Failed while deleting the file";
        case "file-list":
          return "Failed while listing files";
        case "search":
          return "Failed while searching files";
        case "edit":
          return "Failed while editing the file";
        case "todo":
          return "Failed while updating the task list";
        case "agent":
          return "Subtask failed";
        default:
          return `${formatToolName(toolName)} failed`;
      }
    }
    default:
      return `Running ${formatToolName(toolName)}\u2026`;
  }
}
