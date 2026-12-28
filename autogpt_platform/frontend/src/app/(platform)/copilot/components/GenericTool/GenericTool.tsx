"use client";

import React, { useContext } from "react";
import { ToolUIPart } from "ai";
import { HIDDEN_FROM_REPLAY } from "@/lib/replay-privacy";
import { cn } from "@/lib/utils";
import { MorphingTextAnimation } from "../MorphingTextAnimation/MorphingTextAnimation";
import { ToolAccordion } from "../ToolAccordion/ToolAccordion";
import {
  ContentCodeBlock,
  ContentMessage,
} from "../ToolAccordion/AccordionContent";
import { OrbitLoader } from "../OrbitLoader/OrbitLoader";
import { ChatCopyContext } from "../ChatMessagesContainer/ChatCopyContext";
import {
  isBlankOutput,
  isEmptyResult,
  NOTHING_FOUND,
} from "../ToolChain/resultHelpers";
import {
  globalRegistry,
  OutputItem,
} from "@/components/contextual/OutputRenderers";
import type { OutputMetadata } from "@/components/contextual/OutputRenderers";
import {
  TOOL_TASK_OUTPUT,
  type ToolCategory,
  extractToolName,
  getAnimationText,
  getToolCategory,
  truncate,
  truncateForHover,
} from "./helpers";
import { getSubWorkAccordionData } from "./subWorkAccordion";
import {
  AlertDiamondIcon,
  CheckListIcon,
  CheckmarkCircle02Icon,
  CircleDashedIcon,
  CircleIcon,
  ComputerIcon,
  Delete02Icon,
  FileEmpty02Icon,
  Files01Icon,
  Globe02Icon,
  PencilIcon,
  ReloadIcon,
  Robot01Icon,
  Search01Icon,
  Settings01Icon,
  TerminalIcon,
} from "@hugeicons/core-free-icons";
import { Icon } from "@/components/atoms/Icon/Icon";
import { Text } from "@/components/atoms/Text/Text";
import {
  Tooltip,
  TooltipContent,
  TooltipPortal,
  TooltipTrigger,
} from "@/components/atoms/Tooltip/BaseTooltip";

interface Props {
  part: ToolUIPart;
}

function RenderMedia({
  value,
  metadata,
}: {
  value: string;
  metadata: OutputMetadata;
}) {
  const renderer = globalRegistry.getRenderer(value, metadata);
  if (!renderer) return null;
  return <OutputItem value={value} metadata={metadata} renderer={renderer} />;
}

/* ------------------------------------------------------------------ */
/*  Tool icon                                                          */
/* ------------------------------------------------------------------ */

function ToolIcon({
  category,
  isStreaming,
  isError,
}: {
  category: ToolCategory;
  isStreaming: boolean;
  isError: boolean;
}) {
  if (isError) {
    return <Icon icon={AlertDiamondIcon} size={14} tone="error" />;
  }
  if (isStreaming) {
    return <OrbitLoader size={14} />;
  }

  switch (category) {
    case "bash":
      return <Icon icon={TerminalIcon} size={14} tone="success" />;
    case "web":
      return <Icon icon={Globe02Icon} size={14} tone="success" />;
    case "browser":
      return <Icon icon={ComputerIcon} size={14} tone="success" />;
    case "file-read":
      return <Icon icon={FileEmpty02Icon} size={14} tone="success" />;
    case "file-write":
      return <Icon icon={FileEmpty02Icon} size={14} tone="success" />;
    case "file-delete":
      return <Icon icon={Delete02Icon} size={14} tone="success" />;
    case "file-list":
      return <Icon icon={Files01Icon} size={14} tone="success" />;
    case "search":
      return <Icon icon={Search01Icon} size={14} tone="success" />;
    case "edit":
      return <Icon icon={PencilIcon} size={14} tone="success" />;
    case "todo":
      return <Icon icon={CheckListIcon} size={14} tone="success" />;
    case "compaction":
      return <Icon icon={ReloadIcon} size={14} tone="success" />;
    case "agent":
      return <Icon icon={Robot01Icon} size={14} tone="success" />;
    default:
      return <Icon icon={Settings01Icon} size={14} tone="success" />;
  }
}

/* ------------------------------------------------------------------ */
/*  Accordion icon (larger, for the accordion header)                  */
/* ------------------------------------------------------------------ */

function AccordionIcon({ category }: { category: ToolCategory }) {
  switch (category) {
    case "bash":
      return <Icon icon={TerminalIcon} size={32} />;
    case "web":
      return <Icon icon={Globe02Icon} size={32} />;
    case "browser":
      return <Icon icon={ComputerIcon} size={32} />;
    case "file-read":
    case "file-write":
      return <Icon icon={FileEmpty02Icon} size={32} />;
    case "file-delete":
      return <Icon icon={Delete02Icon} size={32} />;
    case "file-list":
      return <Icon icon={Files01Icon} size={32} />;
    case "search":
      return <Icon icon={Search01Icon} size={32} />;
    case "edit":
      return <Icon icon={PencilIcon} size={32} />;
    case "todo":
      return <Icon icon={CheckListIcon} size={32} />;
    case "compaction":
      return <Icon icon={ReloadIcon} size={32} />;
    case "agent":
      return <Icon icon={Robot01Icon} size={32} />;
    default:
      return <Icon icon={Settings01Icon} size={32} />;
  }
}

/* ------------------------------------------------------------------ */
/*  Output parsing helpers                                             */
/* ------------------------------------------------------------------ */

function parseOutput(output: unknown): Record<string, unknown> | null {
  if (!output) return null;
  if (typeof output === "object") return output as Record<string, unknown>;
  if (typeof output === "string") {
    const trimmed = output.trim();
    if (!trimmed) return null;
    try {
      const parsed = JSON.parse(trimmed);
      if (
        typeof parsed === "object" &&
        parsed !== null &&
        !Array.isArray(parsed)
      )
        return parsed;
    } catch {
      // Return as a message wrapper for plain text output
      return { _raw: trimmed };
    }
  }
  return null;
}

/**
 * Extract text from MCP-style content blocks.
 * SDK built-in tools (WebSearch, etc.) may return `{content: [{type:"text", text:"..."}]}`.
 */
function extractMcpText(output: Record<string, unknown>): string | null {
  if (Array.isArray(output.content)) {
    const texts = (output.content as Array<Record<string, unknown>>)
      .filter((b) => b.type === "text" && typeof b.text === "string")
      .map((b) => b.text as string);
    if (texts.length > 0) return texts.join("\n");
  }
  return null;
}

function getStringField(
  obj: Record<string, unknown>,
  ...keys: string[]
): string | null {
  for (const key of keys) {
    if (typeof obj[key] === "string" && obj[key].length > 0)
      return obj[key] as string;
  }
  return null;
}

/* ------------------------------------------------------------------ */
/*  Accordion content per tool category                                */
/* ------------------------------------------------------------------ */

interface AccordionData {
  title: string;
  description?: string;
  content: React.ReactNode;
}

function getBashAccordionData(
  input: unknown,
  output: Record<string, unknown>,
): AccordionData {
  const inp = (input && typeof input === "object" ? input : {}) as Record<
    string,
    unknown
  >;
  const command = typeof inp.command === "string" ? inp.command : "Command";

  const stdout = getStringField(output, "stdout");
  const stderr = getStringField(output, "stderr");
  const exitCode =
    typeof output.exit_code === "number" ? output.exit_code : null;
  const timedOut = output.timed_out === true;
  const message = getStringField(output, "message");

  const title = timedOut
    ? "Command timed out"
    : exitCode !== null && exitCode !== 0
      ? `Command failed (exit ${exitCode})`
      : "Command output";

  // The command itself is already in the subtitle row above; surface the
  // outcome here so scanning the closed accordion tells the reader "how it
  // ended" at a glance.  Prefer the backend's own first line of output
  // (stderr for failures/timeouts — that's where bash_exec writes
  // "Timed out after Xs" and where shells emit "command not found" etc.,
  // stdout for success) over a terse "exit N" so the reader actually sees
  // WHY the command ended.
  const firstNonEmptyLine = (s: string | null): string | null => {
    if (!s) return null;
    const line = s.split("\n").find((l) => l.trim().length > 0);
    return line ? truncate(line.trim(), 80) : null;
  };
  const stderrPreview = firstNonEmptyLine(stderr);
  const stdoutPreview = firstNonEmptyLine(stdout);
  let description: string | undefined;
  if (timedOut) {
    description = stderrPreview ?? "timed out";
  } else if (exitCode !== null && exitCode !== 0) {
    description = stderrPreview
      ? `status code ${exitCode} · ${stderrPreview}`
      : `status code ${exitCode}`;
  } else if (exitCode === 0) {
    description = stdoutPreview ?? "completed";
  } else {
    // Historical sessions persisted before exit_code/timed_out were added
    // fall through here — fall back to the command preview so the closed
    // accordion still tells the reader what ran.
    description = truncate(command, 80);
  }

  return {
    title,
    description,
    content: (
      <div className="space-y-2">
        {command && (
          <div>
            <Text
              variant="small"
              weight="medium"
              leading="4"
              tone="muted"
              className="mb-1"
            >
              command
            </Text>
            <ContentCodeBlock>{command}</ContentCodeBlock>
          </div>
        )}
        {stdout && (
          <div>
            <Text
              variant="small"
              weight="medium"
              leading="4"
              tone="muted"
              className="mb-1"
            >
              stdout
            </Text>
            <ContentCodeBlock>{stdout}</ContentCodeBlock>
          </div>
        )}
        {stderr && (
          <div>
            <Text
              variant="small"
              weight="medium"
              leading="4"
              tone="muted"
              className="mb-1"
            >
              stderr
            </Text>
            <ContentCodeBlock>{stderr}</ContentCodeBlock>
          </div>
        )}
        {!stdout && !stderr && message && (
          <ContentMessage>{message}</ContentMessage>
        )}
      </div>
    ),
  };
}

function getWebAccordionData(
  input: unknown,
  output: Record<string, unknown>,
): AccordionData {
  const inp = (input && typeof input === "object" ? input : {}) as Record<
    string,
    unknown
  >;
  const query = getStringField(inp, "query");
  const url = getStringField(inp, "url") ?? query ?? "Web content";

  const results = Array.isArray(output.results)
    ? (output.results as Array<Record<string, unknown>>)
    : null;

  if (results) {
    const deep = inp.deep === true;
    const noun = deep ? "research source" : "search result";
    const answer = getStringField(output, "answer");
    return {
      title: `${results.length} ${noun}${results.length === 1 ? "" : "s"}`,
      description: query ? truncate(query, 80) : undefined,
      content: (
        <div className="space-y-3">
          {answer && (
            <div className="rounded-md bg-surface-muted p-3 text-body whitespace-pre-wrap text-foreground-body">
              {answer}
            </div>
          )}
          {results.map((r, i) => {
            const title = getStringField(r, "title") ?? "(untitled)";
            const href = getStringField(r, "url") ?? "";
            const snippet = getStringField(r, "snippet");
            const pageAge = getStringField(r, "page_age");
            const citation = typeof r.n === "number" ? r.n : null;
            return (
              <div key={i} className="text-body">
                {citation !== null && (
                  <span className="mr-1.5 text-caption text-foreground-tertiary tabular-nums">
                    [{citation}]
                  </span>
                )}
                {href ? (
                  <a
                    href={href}
                    target="_blank"
                    rel="noopener noreferrer"
                    className="font-medium text-info-foreground hover:underline"
                  >
                    {title}
                  </a>
                ) : (
                  <span className="font-medium">{title}</span>
                )}
                {href && (
                  <div className="text-caption text-foreground-tertiary">
                    {truncate(href, 100)}
                  </div>
                )}
                {snippet && (
                  <p className="mt-0.5 text-foreground-body">{snippet}</p>
                )}
                {pageAge && (
                  <div className="mt-0.5 text-caption text-foreground-subtle">
                    {pageAge}
                  </div>
                )}
              </div>
            );
          })}
        </div>
      ),
    };
  }

  let content = getStringField(output, "content", "text", "_raw");
  if (!content) content = extractMcpText(output);
  if (!content) {
    try {
      const raw = JSON.stringify(output, null, 2);
      if (raw !== "{}") content = raw;
    } catch {
      /* empty */
    }
  }

  const statusCode =
    typeof output.status_code === "number" ? output.status_code : null;
  const message = getStringField(output, "message");

  return {
    title: statusCode ? `Response (${statusCode})` : "Web fetch",
    description: truncate(url, 80),
    content: content ? (
      <ContentCodeBlock>{content}</ContentCodeBlock>
    ) : message ? (
      <ContentMessage>{message}</ContentMessage>
    ) : Object.keys(output).length > 0 ? (
      <ContentCodeBlock>{JSON.stringify(output, null, 2)}</ContentCodeBlock>
    ) : null,
  };
}

function getBrowserAccordionData(
  toolName: string,
  input: unknown,
  output: Record<string, unknown>,
): AccordionData {
  const message = getStringField(output, "message");
  const snapshot = getStringField(output, "snapshot");

  // Screenshot tool: show the file_id so the user knows it was saved
  if (toolName === "browser_screenshot") {
    const fileId = getStringField(output, "file_id");
    const filename = getStringField(output, "filename");
    return {
      title: filename ? `Screenshot: ${filename}` : "Screenshot captured",
      description: fileId ? `file_id: ${fileId}` : undefined,
      content: message ? <ContentMessage>{message}</ContentMessage> : null,
    };
  }

  // Navigate / act tools: show snapshot if available
  const title =
    toolName === "browser_navigate"
      ? (getStringField(output, "title") ?? "Page loaded")
      : (message ?? "Action completed");

  const url = getStringField(output, "url", "current_url");

  return {
    title,
    description: url ? truncate(url, 80) : undefined,
    content: snapshot ? (
      <ContentCodeBlock>{truncate(snapshot, 3000)}</ContentCodeBlock>
    ) : message ? (
      <ContentMessage>{message}</ContentMessage>
    ) : null,
  };
}

function getFileAccordionData(
  category: ToolCategory,
  input: unknown,
  output: Record<string, unknown>,
): AccordionData {
  const inp = (input && typeof input === "object" ? input : {}) as Record<
    string,
    unknown
  >;
  const filePath =
    getStringField(
      inp as Record<string, unknown>,
      "file_path",
      "path",
      "pattern",
    ) ?? "File";
  const content = getStringField(
    output,
    "content",
    "text",
    "preview",
    "content_preview",
    "_raw",
  );
  const message = getStringField(output, "message");

  // Handle base64 content from workspace files
  let displayContent = content;
  const mimeType = getStringField(output, "mime_type");
  const isImage = mimeType?.startsWith("image/");
  if (output.content_base64 && typeof output.content_base64 === "string") {
    if (isImage) {
      // Render image inline — handled below in the JSX
      displayContent = null;
    } else {
      try {
        const bytes = Uint8Array.from(atob(output.content_base64), (c) =>
          c.charCodeAt(0),
        );
        displayContent = new TextDecoder().decode(bytes);
      } catch {
        displayContent = "[Binary content]";
      }
    }
  }

  // Handle MCP-style content blocks from SDK tools (Read, Glob, Grep, Edit)
  if (!displayContent) {
    displayContent = extractMcpText(output);
  }
  // A search or listing that found nothing answers "[]"; a file read keeps
  // its text, even when the file itself holds "[]".
  if (
    (category === "file-list" || category === "search") &&
    displayContent &&
    isBlankOutput(displayContent)
  ) {
    displayContent = NOTHING_FOUND;
  }

  // For edit: show old/new diff; for write: show written content if output is just a status
  const oldString =
    category === "edit"
      ? getStringField(inp as Record<string, unknown>, "old_string")
      : null;
  const newString =
    category === "edit"
      ? getStringField(inp as Record<string, unknown>, "new_string")
      : null;
  const writtenContent =
    category === "file-write"
      ? getStringField(inp as Record<string, unknown>, "content")
      : null;

  // For Glob/list results, try to show file list
  // Files can be either strings (from Glob) or objects (from list_workspace_files)
  const files = Array.isArray(output.files) ? output.files : null;

  // Format file list for display
  let fileListText: string | null = null;
  if (files && files.length > 0) {
    const fileLines = files.map((f: unknown) => {
      if (typeof f === "string") {
        return f;
      }
      if (typeof f === "object" && f !== null) {
        const fileObj = f as Record<string, unknown>;
        // Workspace file format: path (size, mime_type)
        const filePath =
          typeof fileObj.path === "string"
            ? fileObj.path
            : typeof fileObj.name === "string"
              ? fileObj.name
              : "unknown";
        const mimeType =
          typeof fileObj.mime_type === "string" ? fileObj.mime_type : "unknown";
        const size =
          typeof fileObj.size_bytes === "number"
            ? ` (${(fileObj.size_bytes / 1024).toFixed(1)} KB, ${mimeType})`
            : "";
        return `${filePath}${size}`;
      }
      return String(f);
    });
    fileListText = fileLines.join("\n");
  }

  const isWriteOrEdit = category === "file-write" || category === "edit";

  return {
    title:
      message ??
      (isWriteOrEdit ? `Wrote ${truncate(filePath, 60)}` : "File output"),
    description: truncate(filePath, 80),
    content: (
      <div className="space-y-2">
        {oldString && newString != null ? (
          <>
            <div>
              <Text
                variant="small"
                weight="medium"
                leading="4"
                tone="error"
                className="mb-1"
              >
                removed
              </Text>
              <ContentCodeBlock>{oldString}</ContentCodeBlock>
            </div>
            <div>
              <Text
                variant="small"
                weight="medium"
                leading="4"
                tone="success"
                className="mb-1"
              >
                added
              </Text>
              <ContentCodeBlock>{newString}</ContentCodeBlock>
            </div>
          </>
        ) : writtenContent ? (
          <ContentCodeBlock>{writtenContent}</ContentCodeBlock>
        ) : isImage &&
          output.content_base64 &&
          typeof output.content_base64 === "string" ? (
          <RenderMedia
            value={`data:${mimeType};base64,${output.content_base64}`}
            metadata={{
              type: "image",
              mimeType: mimeType ?? undefined,
              filename: filePath ?? undefined,
            }}
          />
        ) : displayContent ? (
          <ContentCodeBlock>{displayContent}</ContentCodeBlock>
        ) : null}
        {fileListText && <ContentCodeBlock>{fileListText}</ContentCodeBlock>}
        {!displayContent && !fileListText && !writtenContent && message && (
          <ContentMessage>{message}</ContentMessage>
        )}
      </div>
    ),
  };
}

interface TodoItem {
  content: string;
  status: "pending" | "in_progress" | "completed";
  activeForm?: string;
}

function getTodoAccordionData(input: unknown): AccordionData {
  const inp = (input && typeof input === "object" ? input : {}) as Record<
    string,
    unknown
  >;
  const todos: TodoItem[] = Array.isArray(inp.todos)
    ? inp.todos.filter(
        (t: unknown): t is TodoItem =>
          typeof t === "object" &&
          t !== null &&
          typeof (t as TodoItem).content === "string",
      )
    : [];

  const completed = todos.filter((t) => t.status === "completed").length;
  const total = todos.length;

  return {
    title: "Task list",
    description: `${completed}/${total} completed`,
    content: (
      <div className="space-y-1 py-1">
        {todos.map((todo, i) => (
          <div key={i} className="flex items-start gap-2 text-caption">
            <span className="mt-0.5 flex-shrink-0">
              {todo.status === "completed" ? (
                <Icon icon={CheckmarkCircle02Icon} size={14} tone="success" />
              ) : todo.status === "in_progress" ? (
                <Icon icon={CircleDashedIcon} size={14} tone="info" />
              ) : (
                <Icon icon={CircleIcon} size={14} tone="subtle" />
              )}
            </span>
            <span
              className={
                todo.status === "completed"
                  ? "text-foreground-tertiary line-through"
                  : todo.status === "in_progress"
                    ? "font-medium text-foreground-base"
                    : "text-foreground-tertiary"
              }
            >
              {todo.content}
            </span>
          </div>
        ))}
      </div>
    ),
  };
}

function getAgentAccordionData(
  toolName: string,
  input: unknown,
  output: Record<string, unknown>,
): AccordionData {
  const inp = (input && typeof input === "object" ? input : {}) as Record<
    string,
    unknown
  >;
  const isAsync = output.isAsync === true || output.status === "async_launched";

  if (toolName === TOOL_TASK_OUTPUT) {
    const status = getStringField(output, "retrieval_status");
    const task = output.task;
    return {
      title: status === "timeout" ? "Subtask still running" : "Subtask result",
      description:
        typeof inp.agentId === "string" ? `Subtask: ${inp.agentId}` : undefined,
      content: task ? (
        <ContentCodeBlock>{JSON.stringify(task, null, 2)}</ContentCodeBlock>
      ) : (
        <ContentMessage>
          {status === "timeout"
            ? "The subtask hasn't finished yet. Results will appear automatically when it's done."
            : "No result available."}
        </ContentMessage>
      ),
    };
  }

  const description =
    getStringField(inp, "description") ?? getStringField(output, "description");
  const agentId = getStringField(output, "agentId");

  return {
    title: isAsync ? "Subtask started (background)" : "Subtask completed",
    description: description ?? agentId ?? undefined,
    content: isAsync ? (
      <ContentMessage>
        Running in the background. Results will appear here when ready.
      </ContentMessage>
    ) : (
      <ContentCodeBlock>{JSON.stringify(output, null, 2)}</ContentCodeBlock>
    ),
  };
}

function getDefaultAccordionData(
  output: Record<string, unknown>,
): AccordionData {
  const message = getStringField(output, "message");
  const raw = output._raw;
  const mcpText = extractMcpText(output);

  let displayContent: string;
  if (typeof raw === "string") {
    displayContent = raw;
  } else if (mcpText) {
    displayContent = isBlankOutput(mcpText) ? NOTHING_FOUND : mcpText;
  } else if (message) {
    displayContent = message;
  } else if (isEmptyResult(output)) {
    displayContent = NOTHING_FOUND;
  } else {
    try {
      displayContent = JSON.stringify(output, null, 2);
    } catch {
      displayContent = String(output);
    }
  }

  return {
    title: "Output",
    description: message ?? undefined,
    content: <ContentCodeBlock>{displayContent}</ContentCodeBlock>,
  };
}

function getAccordionData(
  category: ToolCategory,
  toolName: string,
  input: unknown,
  output: Record<string, unknown>,
): AccordionData {
  switch (category) {
    case "bash":
      return getBashAccordionData(input, output);
    case "web":
      return getWebAccordionData(input, output);
    case "browser":
      return getBrowserAccordionData(toolName, input, output);
    case "file-read":
    case "file-write":
    case "file-delete":
    case "file-list":
    case "search":
    case "edit":
      return getFileAccordionData(category, input, output);
    case "todo":
      return getTodoAccordionData(input);
    case "agent":
      return getAgentAccordionData(toolName, input, output);
    default:
      return getDefaultAccordionData(output);
  }
}

/* ------------------------------------------------------------------ */
/*  Component                                                          */
/* ------------------------------------------------------------------ */

export function GenericTool({ part }: Props) {
  const { tasksOn } = useContext(ChatCopyContext);
  const toolName = extractToolName(part);
  const category = getToolCategory(toolName);
  const isStreaming =
    part.state === "input-streaming" || part.state === "input-available";
  const isError = part.state === "output-error";
  const text = getAnimationText(part, category, { tasksOn });
  // The line is cut to 60 characters; the hover shows the rest. Only when it
  // was actually cut, so a short line doesn't repeat itself in a tooltip.
  const fullText = getAnimationText(part, category, {
    tasksOn,
    summaryLimit: Infinity,
  });
  const isCut = fullText !== text;

  const output = parseOutput(part.output);
  const hasOutput =
    part.state === "output-available" &&
    !!output &&
    Object.keys(output).length > 0;
  const hasError = isError && !!output;

  // TodoWrite: always show accordion from input (the todo list lives in input)
  const hasTodoInput =
    category === "todo" &&
    part.input &&
    typeof part.input === "object" &&
    Array.isArray((part.input as Record<string, unknown>).todos);

  // Compaction shows only a status line — no expandable accordion.
  const showAccordion =
    category !== "compaction" && (hasOutput || hasError || hasTodoInput);
  const accordionData = showAccordion
    ? ((tasksOn ? getSubWorkAccordionData(part, output ?? {}) : null) ??
      getAccordionData(category, toolName, part.input, output ?? {}))
    : null;

  return (
    <div className="py-2">
      <div className="flex min-w-0 items-center gap-2 overflow-hidden text-caption text-foreground-tertiary">
        <ToolIcon
          category={category}
          isStreaming={isStreaming}
          isError={isError}
        />
        {isCut ? (
          <Tooltip disableHoverableContent={false}>
            <TooltipTrigger asChild>
              <div className="min-w-0 flex-1">
                <MorphingTextAnimation
                  text={text}
                  animate={isStreaming}
                  className={isError ? "text-error" : undefined}
                />
              </div>
            </TooltipTrigger>
            <TooltipPortal>
              <TooltipContent
                side="top"
                align="start"
                className="!pointer-events-auto max-h-96 max-w-md overflow-y-auto break-all whitespace-pre-wrap"
                data-testid="tool-full-text"
              >
                <div className={HIDDEN_FROM_REPLAY}>
                  {truncateForHover(fullText)}
                </div>
              </TooltipContent>
            </TooltipPortal>
          </Tooltip>
        ) : (
          <MorphingTextAnimation
            text={text}
            animate={isStreaming}
            className={cn("min-w-0 flex-1", isError ? "text-error" : undefined)}
          />
        )}
      </div>

      {showAccordion && accordionData ? (
        <ToolAccordion
          icon={<AccordionIcon category={category} />}
          title={accordionData.title}
          description={accordionData.description}
          titleClassName={isError ? "text-error" : undefined}
          defaultExpanded={category === "todo"}
        >
          {accordionData.content}
        </ToolAccordion>
      ) : null}
    </div>
  );
}
