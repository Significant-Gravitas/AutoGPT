import { getGetWorkspaceDownloadFileByIdUrl } from "@/app/api/__generated__/endpoints/workspace/workspace";
import type { FileUIPart, UIMessage, UIDataTypes, UITools } from "ai";
import type { LogRow, OverlayPart, TurnLog } from "../stream/turnLog";
import {
  TURN_PAUSED_PART_TYPE,
  turnPauseOfMetadata,
  type TurnPause,
} from "../turnPause";
import { toolDisplayName } from "./toolDisplay";
import { backgroundNotice } from "./backgroundSubtasks";
import { getStandaloneBubbleMetadata } from "./standaloneMessages";
import {
  WORKSPACE_FOLDER_PART_TYPE,
  type WorkspaceFolderPartData,
} from "./workspaceAttachments";

export interface TurnStats {
  durationMs?: number;
  createdAt?: string;
  /** Raw ChatMessage.id (UUID).  Carried for the badge's cancel handler. */
  rawMessageId?: string | null;
  /** True iff this is the latest user message in the session.  The
   *  "Queued" badge anchors on this row whenever the OWNING session's
   *  ``chat_status === "queued"`` (checked at render time). */
  isLatestUserMessage?: boolean;
  /** The ``<session>-seq-N`` id a reload gives this bubble, once its rows are
   *  saved. A live turn's bubble is keyed by the turn instead, and a rating
   *  has to name the saved row. */
  savedMessageId?: string | null;
  /** Who sent a saved user message; null on older rows, which the chat's
   *  creator wrote. Absent on a message not read back from the server yet. */
  authorUserId?: string | null;
}

export type TurnStatsMap = Map<string, TurnStats>;

interface SessionChatMessage {
  id: string | null;
  role: string;
  content: string | null;
  tool_call_id: string | null;
  tool_calls: unknown[] | null;
  sequence: number | null;
  duration_ms: number | null;
  created_at: string | null;
  metadata: Record<string, unknown> | null;
  author_user_id: string | null;
}

function coerceSessionChatMessages(
  rawMessages: unknown[],
): SessionChatMessage[] {
  return rawMessages
    .map((m) => {
      if (!m || typeof m !== "object") return null;
      const msg = m as Record<string, unknown>;

      const role = typeof msg.role === "string" ? msg.role : null;
      if (!role) return null;

      return {
        id: typeof msg.id === "string" ? msg.id : null,
        role,
        content:
          typeof msg.content === "string"
            ? msg.content
            : msg.content == null
              ? null
              : String(msg.content),
        tool_call_id:
          typeof msg.tool_call_id === "string"
            ? msg.tool_call_id
            : msg.tool_call_id == null
              ? null
              : String(msg.tool_call_id),
        tool_calls: Array.isArray(msg.tool_calls) ? msg.tool_calls : null,
        sequence: typeof msg.sequence === "number" ? msg.sequence : null,
        duration_ms:
          typeof msg.duration_ms === "number" ? msg.duration_ms : null,
        // The API mutator transforms ISO strings to Date objects before
        // the data reaches here, so accept both string and Date.
        created_at:
          typeof msg.created_at === "string"
            ? msg.created_at
            : msg.created_at instanceof Date
              ? msg.created_at.toISOString()
              : null,
        metadata:
          msg.metadata && typeof msg.metadata === "object"
            ? (msg.metadata as Record<string, unknown>)
            : null,
        author_user_id:
          typeof msg.author_user_id === "string" ? msg.author_user_id : null,
      };
    })
    .filter((m): m is SessionChatMessage => m !== null);
}

/**
 * Parse the `[Attached files]` block appended by the backend and return
 * the cleaned text plus the reconstructed attachment parts.
 *
 * Backend format (`build_files_block`), with either hint line present or
 * both — a message can attach only folders, so neither may be assumed:
 * ```
 * \n\n[Attached files]
 * - name.jpg (image/jpeg, 191.0 KB), file_id=<uuid>
 * - Q3 (folder, 3 file(s) directly inside), folder_id=<uuid>
 * Use read_workspace_file with the file_id to access file contents.
 * Use list_workspace_files with the folder_id to see what is in a folder.
 * ```
 */
const FILE_HINT =
  "Use read_workspace_file with the file_id to access file contents.";
const FOLDER_HINT =
  "Use list_workspace_files with the folder_id to see what is in a folder.";
// Ends at the LAST hint line, so a hint the block also carries is never left
// behind as raw text in the user's bubble.
const ATTACHED_FILES_RE = new RegExp(
  `\\n?\\n?\\[Attached files\\]\\n([\\s\\S]*?)(?:${escapeRe(FILE_HINT)}|${escapeRe(FOLDER_HINT)})(?:\\n(?:${escapeRe(FILE_HINT)}|${escapeRe(FOLDER_HINT)}))*`,
);
const FILE_LINE_RE = /^- (.+) \(([^,]+),\s*[\d.]+ KB\), file_id=([0-9a-f-]+)$/;
const FOLDER_LINE_RE =
  /^- (.+) \(folder, (\d+) file\(s\) directly inside\), folder_id=([0-9a-f-]+)$/;

function escapeRe(text: string): string {
  return text.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
}

interface WorkspaceFolderUiPart {
  type: typeof WORKSPACE_FOLDER_PART_TYPE;
  data: WorkspaceFolderPartData;
}

/** Default file URL builder — routes through the authed workspace
 *  download endpoint.  Public viewers override this via the
 *  ``fileUrlBuilder`` option on the conversion helper. */
function defaultWorkspaceFileUrl(fileId: string): string {
  return `/api/proxy${getGetWorkspaceDownloadFileByIdUrl(fileId)}`;
}

function extractFileParts(
  content: string,
  fileUrlBuilder: (fileId: string) => string,
): {
  cleanText: string;
  fileParts: FileUIPart[];
  folderParts: WorkspaceFolderUiPart[];
} {
  const match = content.match(ATTACHED_FILES_RE);
  if (!match) return { cleanText: content, fileParts: [], folderParts: [] };

  const cleanText = content.replace(match[0], "").trim();
  const lines = match[1].trim().split("\n");
  const fileParts: FileUIPart[] = [];
  const folderParts: WorkspaceFolderUiPart[] = [];

  for (const line of lines) {
    const trimmed = line.trim();
    const folder = trimmed.match(FOLDER_LINE_RE);
    if (folder) {
      const [, name, fileCount, id] = folder;
      folderParts.push({
        type: WORKSPACE_FOLDER_PART_TYPE,
        data: { id, name, fileCount: Number(fileCount) },
      });
      continue;
    }
    const m = trimmed.match(FILE_LINE_RE);
    if (!m) continue;
    const [, filename, mimeType, fileId] = m;
    fileParts.push({
      type: "file",
      filename,
      mediaType: mimeType,
      url: fileUrlBuilder(fileId),
    });
  }

  return { cleanText, fileParts, folderParts };
}

function safeJsonParse(value: string): unknown {
  try {
    return JSON.parse(value) as unknown;
  } catch {
    return value;
  }
}

function toToolInput(rawArguments: unknown): unknown {
  if (typeof rawArguments === "string") {
    const trimmed = rawArguments.trim();
    return trimmed ? safeJsonParse(trimmed) : {};
  }
  if (rawArguments && typeof rawArguments === "object") return rawArguments;
  return {};
}

/**
 * The backend sometimes persists a TodoWrite *result* without persisting the
 * assistant tool_calls row that carries its input (observed on the final
 * all-completed update of a turn). Dropping it leaves the newest surviving
 * TodoWrite input stale — an earlier "in_progress" snapshot — so the task
 * progress UI shows work still running after the turn finished. Recover the
 * list from the orphan result's ``todos`` and synthesize the missing part.
 */
function orphanTodoWriteResultToPart(
  msg: Pick<SessionChatMessage, "tool_call_id" | "content">,
  consumedToolCallIds: ReadonlySet<string>,
) {
  const toolCallId = msg.tool_call_id?.trim();
  if (!toolCallId || consumedToolCallIds.has(toolCallId)) {
    return null;
  }
  if (typeof msg.content !== "string") return null;
  const parsed = safeJsonParse(msg.content);
  if (!parsed || typeof parsed !== "object") return null;
  const output = parsed as { type?: unknown; todos?: unknown };
  const { type, todos } = output;
  if (!Array.isArray(todos) || (todos.length === 0 && type !== "todo_write"))
    return null;
  return {
    type: "tool-TodoWrite",
    toolCallId,
    state: "output-available",
    input: { todos },
    output,
  } satisfies UiPart;
}

function collectConsumedToolCallIds(
  messages: SessionChatMessage[],
): Set<string> {
  const ids = new Set<string>();
  for (const msg of messages) {
    if (!Array.isArray(msg.tool_calls)) continue;
    for (const rawToolCall of msg.tool_calls) {
      if (!rawToolCall || typeof rawToolCall !== "object") continue;
      const id = String((rawToolCall as { id?: unknown }).id ?? "").trim();
      if (id) ids.add(id);
    }
  }
  return ids;
}

// Capture trailing sequence number from a hydrated UIMessage id of the
// shape ``<sessionId>-seq-<N>``.  Streaming-path ids (AI SDK uuids) and
// idx-based fallback ids (``-idx-<N>``) don't match — return null so the
// caller refuses the merge in those cases (the safer default).
const HYDRATED_ID_SEQ_RE = /-seq-(\d+)$/;

export function extractDbSequence(uiMessage: UIMessage): number | null {
  if (typeof uiMessage.id !== "string") return null;
  const match = HYDRATED_ID_SEQ_RE.exec(uiMessage.id);
  return match ? Number(match[1]) : null;
}

// A bubble's id names one of its rows, so the rows it draws are known part by
// part. Held beside the parts, never in message metadata: any metadata stops
// two bubbles joining (`concatWithAssistantMerge`). A part keeps its row only
// while it stays the same object, or through a copy made with
// `withStoredRowOf`; any other copy reads as streamed.
const storedRowOfPart = new WeakMap<object, number>();

/** The stored row a hydrated part was drawn from; null for a streamed part. */
export function storedRowOf(part: object): number | null {
  return storedRowOfPart.get(part) ?? null;
}

/** `copy`, drawn from the stored row `part` was drawn from. */
export function withStoredRowOf<Copy extends object>(
  part: object,
  copy: Copy,
): Copy {
  recordStoredRow(copy, storedRowOf(part));
  return copy;
}

function recordStoredRow(part: object, sequence: number | null) {
  if (sequence !== null) storedRowOfPart.set(part, sequence);
}

/**
 * Concatenate two UIMessage arrays, merging consecutive assistant messages
 * at the join point so that reasoning + response parts stay in a single bubble.
 *
 * Within each page, `convertChatSessionMessagesToUiMessages` already merges
 * consecutive assistant DB rows.  This handles the boundary between pages
 * (or between older-pages and the current/streaming page).
 *
 * The merge is gated on **DB-sequence adjacency**: extract the trailing
 * ``-seq-N`` from each id and only merge when ``firstSeq === lastSeq + 1``.
 * Without that check, a hydration-race window (where a user/reasoning row
 * exists in the DB but has not yet been hydrated into either page) would
 * silently swallow the missing row by stitching the two surrounding
 * assistant bubbles into one — matching the chip-disappearing /
 * "merged as previous chat" report.
 */
export function concatWithAssistantMerge(
  a: UIMessage<unknown, UIDataTypes, UITools>[],
  b: UIMessage<unknown, UIDataTypes, UITools>[],
): UIMessage<unknown, UIDataTypes, UITools>[] {
  if (a.length === 0) return b;
  if (b.length === 0) return a;
  const last = a[a.length - 1];
  const first = b[0];
  // Metadata-carrying bubbles (expert run posts → WorkCard) must keep their
  // identity across page boundaries too: merging one into a plain assistant
  // reply either drops the card or absorbs the reply into it.
  if (
    last.role !== "assistant" ||
    first.role !== "assistant" ||
    last.metadata ||
    first.metadata
  ) {
    return [...a, ...b];
  }
  // Both sides assistant — only merge when the underlying DB sequences are
  // strictly adjacent (no skipped user / reasoning row between them that a
  // hydration race could be hiding).  Streaming-path ids fail extraction and
  // refuse the merge, which is fine: the streaming consumer handles its own
  // assistant continuity inside the active turn.
  const lastSeq = extractDbSequence(last);
  const firstSeq = extractDbSequence(first);
  if (lastSeq === null || firstSeq === null || firstSeq !== lastSeq + 1) {
    return [...a, ...b];
  }
  return [
    ...a.slice(0, -1),
    { ...last, parts: [...last.parts, ...first.parts] },
    ...b.slice(1),
  ];
}

/**
 * Extract a toolCallId → output map from raw API messages.
 * Used to provide cross-page tool output context when converting
 * older pages that may have assistant tool_calls whose results
 * are in a newer page.
 */
export function extractToolOutputsFromRaw(
  rawMessages: unknown[],
): Map<string, unknown> {
  const map = new Map<string, unknown>();
  for (const raw of rawMessages) {
    if (!raw || typeof raw !== "object") continue;
    const msg = raw as Record<string, unknown>;
    if (
      msg.role === "tool" &&
      typeof msg.tool_call_id === "string" &&
      msg.content != null
    ) {
      map.set(
        msg.tool_call_id,
        typeof msg.content === "string" ? msg.content : String(msg.content),
      );
    }
  }
  return map;
}

export function convertChatSessionMessagesToUiMessages(
  sessionId: string,
  rawMessages: unknown[],
  options?: {
    isComplete?: boolean;
    /** Tool outputs from adjacent pages, for cross-page tool_call matching. */
    extraToolOutputs?: Map<string, unknown>;
    /** Override the URL emitted for attached-file ``FileUIPart``s.
     *  The default routes through the authed workspace download
     *  endpoint; public-share viewers pass a token-aware builder that
     *  hits ``/api/public/shared/chats/<token>/files/<id>/download``
     *  so anonymous readers can render attachments. */
    fileUrlBuilder?: (fileId: string) => string;
    /** ``active_stream.started_at`` of the turn the backend is still
     *  running. Rows persisted at/after it belong to that turn, so they are
     *  kept out of the preceding turn's bubble and the first of them is
     *  reported as ``activeTurnStartId``. A backend-started turn (engine
     *  switch continuation) has no user row to separate it, so this is the
     *  only boundary the resume path can trim against. */
    activeTurnStartedAt?: string | null;
  },
): {
  messages: UIMessage<unknown, UIDataTypes, UITools>[];
  stats: TurnStatsMap;
  /** Id of the first hydrated message belonging to the still-running turn. */
  activeTurnStartId: string | null;
} {
  const fileUrlBuilder = options?.fileUrlBuilder ?? defaultWorkspaceFileUrl;
  const messages = coerceSessionChatMessages(rawMessages);
  // Find the most-recent user message — when the session is queued, this
  // is the message that's waiting and renders the "Queued" badge.
  const latestUserMessageIndex = messages.findLastIndex(
    (m) => m.role === "user",
  );
  const toolOutputsByCallId = new Map<string, unknown>();

  // Seed with extra tool outputs from adjacent pages first;
  // outputs from this page will override if present in both.
  if (options?.extraToolOutputs) {
    for (const [id, output] of options.extraToolOutputs) {
      toolOutputsByCallId.set(id, output);
    }
  }

  for (const msg of messages) {
    if (msg.role !== "tool") continue;
    const toolCallId = msg.tool_call_id?.trim();
    if (!toolCallId) continue;
    if (msg.content == null) continue;
    toolOutputsByCallId.set(toolCallId, msg.content);
  }

  const uiMessages: UIMessage<unknown, UIDataTypes, UITools>[] = [];
  const stats: TurnStatsMap = new Map();
  const consumedToolCallIds = collectConsumedToolCallIds(messages);
  const activeTurnStartMs = options?.activeTurnStartedAt
    ? Date.parse(options.activeTurnStartedAt)
    : NaN;
  let activeTurnStartIndex: number | null = null;

  function startsActiveTurn(msg: SessionChatMessage): boolean {
    if (activeTurnStartIndex !== null) return false;
    if (Number.isNaN(activeTurnStartMs) || !msg.created_at) return false;
    return Date.parse(msg.created_at) >= activeTurnStartMs;
  }

  function patchStats(id: string, patch: Partial<TurnStats>) {
    const existing = stats.get(id) ?? {};
    stats.set(id, { ...existing, ...patch });
  }

  messages.forEach((msg, idx) => {
    if (msg.role === "tool") {
      // Orphan TodoWrite results (no matching assistant tool_calls row) carry
      // the newest task-list state — fold a synthetic part into the previous
      // assistant bubble so progress UIs see it. TodoWrite renders as null in
      // chat, so this adds no visible bubble content.
      const orphanPart = orphanTodoWriteResultToPart(msg, consumedToolCallIds);
      if (orphanPart) {
        recordStoredRow(orphanPart, msg.sequence);
        const prevUI = uiMessages[uiMessages.length - 1];
        if (prevUI && prevUI.role === "assistant") {
          // The bubble keeps its id, which a rating names the reply by, and
          // only an assistant or reasoning row can be rated. The part's row
          // says the bubble now reaches this one.
          prevUI.parts.push(orphanPart);
        } else {
          uiMessages.push({
            id:
              msg.sequence != null
                ? `${sessionId}-seq-${msg.sequence}`
                : `${sessionId}-idx-${idx}`,
            role: "assistant",
            parts: [orphanPart],
          });
        }
      }
      return;
    }
    if (
      msg.role !== "user" &&
      msg.role !== "assistant" &&
      msg.role !== "reasoning"
    )
      return;

    // Cancelled rows stay visible in the conversation as orphan user
    // bubbles (no AI follow-up after them).  We don't emit a separate
    // "Cancelled" indicator — the row's lack of a response, combined
    // with the user remembering they just clicked X, communicates it.

    // Role=="reasoning" rows carry extended_thinking content.  Treat them as
    // contributing a reasoning part to the surrounding assistant bubble —
    // the consecutive-assistant merge below then folds them into the same
    // UIMessage as the text that follows.
    const notice = backgroundNotice(msg.metadata);
    const uiRole: "user" | "assistant" =
      msg.role === "reasoning" || notice ? "assistant" : msg.role;

    const parts = buildRowParts(notice ? { ...msg, content: notice } : msg, {
      toolOutputsByCallId,
      fileUrlBuilder,
      unanswered: options?.isComplete ? "completed" : "input-available",
    });
    if (parts.length === 0) return;
    for (const part of parts) recordStoredRow(part, msg.sequence);

    // Merge consecutive assistant messages (including reasoning rows) into a
    // single UIMessage to avoid split bubbles on page reload.
    //
    // The merged bubble's ``id`` advances to the LAST DB sequence in the
    // group (i.e. the row we are currently appending) so
    // ``concatWithAssistantMerge`` can read the correct adjacency from the
    // id alone — without that, a merged bubble holding seq=5+6 would still
    // be keyed ``-seq-5``, and a cross-page assistant at seq=7 would fail
    // the ``firstSeq === lastSeq + 1`` check (7 !== 5+1) and split into two
    // bubbles instead of joining the ongoing turn.
    // A run-post or a skipped-run note carries structured ``metadata`` the
    // thread renders as a card. Keep it as its own bubble — never fold it
    // into a neighbouring assistant turn (either direction), or the card
    // loses its identity.
    const standaloneMetadata = getStandaloneBubbleMetadata(msg.metadata);
    // The still-running turn opens its own bubble even when it follows an
    // assistant row: merging it into the completed answer above would make
    // the resume path (which replays that turn alone) drop both.
    const opensActiveTurn = uiRole === "assistant" && startsActiveTurn(msg);

    const prevUI = uiMessages[uiMessages.length - 1];
    if (
      uiRole === "assistant" &&
      !notice &&
      !opensActiveTurn &&
      prevUI &&
      prevUI.role === "assistant" &&
      !getStandaloneBubbleMetadata(prevUI.metadata) &&
      !standaloneMetadata
    ) {
      prevUI.parts.push(...parts);
      const oldId = prevUI.id;
      const newId =
        msg.sequence != null
          ? `${sessionId}-seq-${msg.sequence}`
          : `${sessionId}-idx-${idx}`;
      if (newId !== oldId) {
        // Migrate stats over to the new id and let the old key go.
        const existingStats = stats.get(oldId);
        stats.delete(oldId);
        if (existingStats) stats.set(newId, existingStats);
        prevUI.id = newId;
      }
      // Capture duration on merged message (last assistant msg wins)
      if (msg.duration_ms != null) {
        patchStats(prevUI.id, { durationMs: msg.duration_ms });
      }
      // Advance createdAt to the latest row in the merge so the live
      // "Thinking Xs" counter anchors to the most recent sub-step rather
      // than the turn's first assistant row.
      const existingCreatedAt = stats.get(prevUI.id)?.createdAt;
      if (
        msg.created_at &&
        (!existingCreatedAt || msg.created_at > existingCreatedAt)
      ) {
        patchStats(prevUI.id, { createdAt: msg.created_at });
      }
      return;
    }

    // Fall back to the loop index when sequence is unexpectedly absent so
    // multiple sequence-less messages don't collide on the same React key.
    const msgId =
      msg.sequence != null
        ? `${sessionId}-seq-${msg.sequence}`
        : `${sessionId}-idx-${idx}`;
    uiMessages.push({
      id: msgId,
      role: uiRole,
      parts,
      ...(msg.metadata ? { metadata: msg.metadata } : {}),
    });
    if (opensActiveTurn) activeTurnStartIndex = uiMessages.length - 1;

    const patch: Partial<TurnStats> = {};
    if (msg.created_at) patch.createdAt = msg.created_at;
    if (uiRole === "assistant" && msg.duration_ms != null) {
      patch.durationMs = msg.duration_ms;
    }
    if (uiRole === "user") {
      // Queue badge consumes ``rawMessageId`` for its cancel handler and
      // ``isLatestUserMessage`` to pick the anchor row.  The badge's
      // gating on ``session.chat_status === "queued"`` is the consumer's
      // (ChatMessagesContainer's) concern.
      patch.rawMessageId = msg.id;
      patch.isLatestUserMessage = idx === latestUserMessageIndex;
      patch.authorUserId = msg.author_user_id;
    }
    if (Object.keys(patch).length > 0) patchStats(msgId, patch);
  });

  return {
    messages: uiMessages,
    stats,
    activeTurnStartId:
      activeTurnStartIndex === null
        ? null
        : (uiMessages[activeTurnStartIndex]?.id ?? null),
  };
}

type UiMessage = UIMessage<unknown, UIDataTypes, UITools>;
type UiPart = UiMessage["parts"][number];

interface RowPartsContext {
  toolOutputsByCallId: Map<string, unknown>;
  fileUrlBuilder: (fileId: string) => string;
  /** How a tool call with no output renders: still running, or the turn is over. */
  unanswered: "input-available" | "completed" | "interrupted";
  /** A block is still writing into this row. */
  streaming?: boolean;
}

function buildRowParts(msg: SessionChatMessage, ctx: RowPartsContext) {
  // A pause marker draws the Paused card. The pause rides on the part rather
  // than the message, because merged assistant bubbles drop row metadata.
  const pause =
    msg.role === "assistant" ? turnPauseOfMetadata(msg.metadata) : null;
  if (pause) return [pausePart(msg, pause)];

  const textState = ctx.streaming ? "streaming" : "done";
  const parts: UiPart[] = [];

  if (typeof msg.content === "string" && msg.content.trim()) {
    if (msg.role === "reasoning") {
      parts.push({ type: "reasoning", text: msg.content, state: textState });
    } else if (msg.role === "user") {
      const { cleanText, fileParts, folderParts } = extractFileParts(
        msg.content,
        ctx.fileUrlBuilder,
      );
      if (cleanText) {
        parts.push({ type: "text", text: cleanText, state: "done" });
      }
      parts.push(...fileParts);
      parts.push(...(folderParts as UiPart[]));
    } else {
      parts.push({ type: "text", text: msg.content, state: textState });
    }
  }

  if (msg.role !== "user" && Array.isArray(msg.tool_calls)) {
    for (const rawToolCall of msg.tool_calls) {
      const part = toolCallPart(rawToolCall, ctx);
      if (part) parts.push(part);
    }
  }

  // User messages must always be rendered, even with empty content, so the
  // initial prompt is visible when reloading a session.
  if (parts.length === 0 && msg.role === "user") {
    parts.push({ type: "text", text: "", state: "done" });
  }
  return parts;
}

// Keyed by the row, so whatever the card remembers about itself (a "Stop
// here") outlives the bubble id, which moves as later rows merge in.
function pausePart(msg: SessionChatMessage, pause: TurnPause): UiPart {
  const id = msg.sequence != null ? `seq-${msg.sequence}` : msg.id;
  return {
    type: TURN_PAUSED_PART_TYPE,
    ...(id ? { id } : {}),
    data: pause,
  } as UiPart;
}

// Only the marker the backend saves for a call the turn cut short
// (`INTERRUPTED_TOOL_OUTPUT` in `copilot/sdk/response_adapter.py`): a tool's own
// result may say `interrupted` too, and its output must still show.
function isInterruptedToolOutput(output: unknown) {
  if (output === null || typeof output !== "object") return false;
  const fields = output as Record<string, unknown>;
  return (
    Object.keys(fields).length === 2 &&
    fields.interrupted === true &&
    fields.error === "Interrupted"
  );
}

function toolCallPart(rawToolCall: unknown, ctx: RowPartsContext) {
  if (!rawToolCall || typeof rawToolCall !== "object") return null;
  const toolCall = rawToolCall as {
    id?: unknown;
    display_name?: unknown;
    function?: { name?: unknown; arguments?: unknown };
  };
  const toolCallId = String(toolCall.id ?? "").trim();
  const toolName = String(toolCall.function?.name ?? "").trim();
  if (!toolCallId || !toolName) return null;

  const base = {
    type: `tool-${toolName}` as const,
    toolCallId,
    title: toolDisplayName(toolCall.display_name) ?? undefined,
    input: toToolInput(toolCall.function?.arguments),
  };
  const output = ctx.toolOutputsByCallId.get(toolCallId);
  if (output !== undefined) {
    const parsed = typeof output === "string" ? safeJsonParse(output) : output;
    if (isInterruptedToolOutput(parsed)) {
      return {
        ...base,
        state: "output-error",
        errorText: "Interrupted",
      } as UiPart;
    }
    return {
      ...base,
      state: "output-available",
      output: parsed,
    } as UiPart;
  }
  // Session is complete (no active stream) but this tool call has no output
  // in the DB — mark as completed to stop stale spinners.
  if (ctx.unanswered === "completed") {
    return { ...base, state: "output-available", output: "" } as UiPart;
  }
  if (ctx.unanswered === "interrupted") {
    return {
      ...base,
      state: "output-error",
      errorText: "Interrupted",
    } as UiPart;
  }
  return { ...base, state: "input-available" } as UiPart;
}

/**
 * Render a live turn from its log with the same row rules as hydration, so a
 * reload shows what the stream showed. A message whose rows, open flags,
 * tool outputs and overlay did not change is returned as the same object, so
 * React skips it.
 */
export function createTurnLogRenderer(
  fileUrlBuilder: (fileId: string) => string = defaultWorkspaceFileUrl,
) {
  let memo = new Map<string, { deps: unknown[]; message: UiMessage }>();

  return function renderTurnLog(log: TurnLog): UiMessage[] {
    const outputs = new Map<string, unknown>();
    for (const row of log.rows) {
      if (row.role === "tool" && row.toolCallId) {
        outputs.set(row.toolCallId, row.content);
      }
    }
    const turnOver = log.status === "finished" || log.status === "failed";
    const streamingRows = new Set(
      Object.values(log.blocks)
        .filter((block) => block.open && block.row !== null)
        .map((block) => block.row),
    );
    const stepIsEmpty =
      log.openStep !== null &&
      log.openStep.rows === log.rows &&
      log.openStep.overlay === log.overlay;
    const ctx: RowPartsContext = {
      toolOutputsByCallId: outputs,
      fileUrlBuilder,
      unanswered: turnOver ? "interrupted" : "input-available",
    };

    const { groups, orphanParts } = groupTurnRows(log);
    const next = new Map<string, { deps: unknown[]; message: UiMessage }>();
    const messages = groups.map((group, index) => {
      const trailingStep = stepIsEmpty && index === groups.length - 1;
      const rows = group.rows.map((i) => log.rows[i]);
      const deps: unknown[] = [
        ctx.unanswered,
        trailingStep,
        ...group.rows.flatMap((i) => [log.rows[i], streamingRows.has(i)]),
        ...rows.flatMap((row) => row.toolCalls.map((c) => outputs.get(c.id))),
        ...group.overlay,
      ];
      const cached = memo.get(group.key);
      const message =
        cached && sameDeps(cached.deps, deps)
          ? cached.message
          : buildGroupMessage(
              group,
              log.rows,
              streamingRows,
              trailingStep,
              ctx,
              orphanParts,
            );
      next.set(group.key, { deps, message });
      return message;
    });
    memo = next;
    return messages;
  };
}

/**
 * The id a reload gives each assistant bubble of a turn: its last saved row's
 * sequence, as ``convertChatSessionMessagesToUiMessages`` keys a merged bubble.
 */
export function savedTurnBubbleIds(
  sessionId: string,
  log: TurnLog,
): Map<string, string> {
  const ids = new Map<string, string>();
  for (const group of groupTurnRows(log).groups) {
    if (group.role !== "assistant") continue;
    const messageRows = group.rows
      .map((i) => log.rows[i])
      .filter((row) => row.role !== "tool");
    const sequence = messageRows.length
      ? messageRows.findLast((row) => row.sequence !== null)?.sequence
      : log.rows[group.rows[0]]?.sequence;
    if (sequence != null) ids.set(group.key, `${sessionId}-seq-${sequence}`);
  }
  return ids;
}

interface TurnGroup {
  key: string;
  role: "user" | "assistant";
  /** Indices of rows that emit parts, including identified orphan task-list updates. */
  rows: number[];
  overlay: OverlayPart[];
}

/**
 * Consecutive assistant and reasoning rows share a bubble, as on reload. The
 * keys never depend on sequences: the first assistant bubble is the turn's,
 * and a later one is keyed by the drained follow-up it answers.
 */
function groupTurnRows(log: TurnLog) {
  const turn = log.turnId ?? "";
  const groups: TurnGroup[] = [];
  const orphanParts = new Map<number, UiPart>();
  const consumedToolCallIds = new Set(
    log.rows.flatMap((row) => row.toolCalls.map((call) => call.id.trim())),
  );
  const groupOfRow: number[] = [];
  let afterUser: string | null = null;
  const assistantKey = () =>
    afterUser ? `turn:${turn}:after:${afterUser}` : `turn:${turn}`;

  log.rows.forEach((row, i) => {
    if (row.role === "tool") {
      const orphan = orphanTodoWriteResultToPart(
        { tool_call_id: row.toolCallId, content: row.content },
        consumedToolCallIds,
      );
      if (orphan?.output.type === "todo_write") orphanParts.set(i, orphan);
    }
    const last = groups[groups.length - 1];
    if (row.role === "user") {
      groups.push({ key: row.key, role: "user", rows: [i], overlay: [] });
      afterUser = row.key;
    } else if (row.role !== "tool" || orphanParts.has(i)) {
      if (last?.role === "assistant") last.rows.push(i);
      else {
        groups.push({
          key: assistantKey(),
          role: "assistant",
          rows: [i],
          overlay: [],
        });
      }
    }
    groupOfRow[i] = groups.length - 1;
  });

  for (const part of log.overlay) {
    const from = part.anchor === 0 ? -1 : groupOfRow[part.anchor - 1];
    let target =
      from >= 0 && groups[from].role === "assistant"
        ? from
        : groups.findIndex((g, gi) => gi > from && g.role === "assistant");
    if (target === -1) {
      groups.push({
        key: assistantKey(),
        role: "assistant",
        rows: [],
        overlay: [],
      });
      target = groups.length - 1;
    }
    groups[target].overlay.push(part);
  }
  return { groups, orphanParts };
}

function buildGroupMessage(
  group: TurnGroup,
  rows: readonly LogRow[],
  streamingRows: Set<number | null>,
  trailingStep: boolean,
  ctx: RowPartsContext,
  orphanParts: ReadonlyMap<number, UiPart>,
): UiMessage {
  const parts: UiPart[] = [];
  let overlayIndex = 0;
  const flushOverlayBefore = (rowIndex: number) => {
    while (
      overlayIndex < group.overlay.length &&
      group.overlay[overlayIndex].anchor <= rowIndex
    ) {
      const { type, entryId, data } = group.overlay[overlayIndex++];
      parts.push({ type, id: entryId, data } as UiPart);
    }
  };
  for (const index of group.rows) {
    flushOverlayBefore(index);
    const orphan = orphanParts.get(index);
    if (orphan) {
      parts.push(orphan);
      continue;
    }
    parts.push(
      ...buildRowParts(sessionRowOf(rows[index]), {
        ...ctx,
        streaming: streamingRows.has(index),
      }),
    );
  }
  flushOverlayBefore(Infinity);
  if (trailingStep) parts.push({ type: "step-start" });
  const firstMessageRow = group.rows.find(
    (index) => rows[index].role !== "tool",
  );
  const metadata =
    firstMessageRow !== undefined ? rows[firstMessageRow].metadata : null;
  return {
    id: group.key,
    role: group.role,
    parts,
    ...(metadata ? { metadata } : {}),
  };
}

function sessionRowOf(row: LogRow): SessionChatMessage {
  return {
    id: null,
    role: row.role,
    content: row.content,
    tool_call_id: row.toolCallId,
    tool_calls: row.toolCalls.map((call) => ({
      id: call.id,
      display_name: call.displayName,
      function: { name: call.name, arguments: call.input },
    })),
    sequence: row.sequence,
    duration_ms: null,
    created_at: null,
    metadata: row.metadata,
    author_user_id: null,
  };
}

function sameDeps(a: unknown[], b: unknown[]) {
  return a.length === b.length && a.every((value, i) => Object.is(value, b[i]));
}
