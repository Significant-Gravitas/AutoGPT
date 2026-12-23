import { WORKSPACE_FOLDER_PART_TYPE } from "./helpers/workspaceAttachments";
import { environment } from "@/services/environment";
import { ApiError } from "@/lib/autogpt-server-api/helpers";
import { signOutIfRefused } from "@/lib/auth/account-banned";
import {
  organizationRefusalMessage,
  withRefusedScopeHandling,
} from "@/services/org-team/lost-organization";
import { DefaultChatTransport } from "ai";
import type { ChatTransport, FileUIPart, UIMessage } from "ai";
import { v4 as uuidv4 } from "uuid";

import { getAutopilotModeChoice } from "./autopilotModeStore";
import { getLlmEndpointChoice } from "./llmEndpointStore";
import { holdBehindStops } from "./chatRequestOrder";
import { createSmoothingTransform } from "./copilotStreamSmoothing";
import { getKickoffExpertIdFromMetadata } from "./expertKickoff";
import { getCopilotAuthHeaders, type CopilotTenantScope } from "./helpers";
import { createShadowFetch } from "./stream/turnShadow";
import { isVoiceTurn } from "./voice/pendingVoiceStart";
import { isTokenDevtoolEnabled } from "./tokenDevtool/gate";
import { createUsageCapturingFetch } from "./tokenDevtool/usageTap";
import type { CopilotLlmModel } from "./store";

export interface MutableValue<T> {
  current: T;
}

interface CreateTransportArgs {
  sessionId: string;
  /**
   * Ref to the current model tier, rather than a captured value, so a
   * mid-session change is picked up on the next send.
   */
  copilotModelRef: MutableValue<CopilotLlmModel | undefined>;
  tenantScopeRef: MutableValue<CopilotTenantScope | undefined>;
}

/**
 * `DefaultChatTransport` with typewriter smoothing on live sends.
 *
 * POST streams (new user turns) are piped through the word-pacing transform
 * so bursty backend deltas render as steady text. GET-resume streams are
 * deliberately left raw — they replay the whole turn from `0-0`, and slow-
 * typing already-produced history would be worse than a single jump.
 */
class SmoothedCopilotChatTransport extends DefaultChatTransport<UIMessage> {
  // A resume replays the turn from its first chunk (see
  // `prepareReconnectToStreamRequest`), so the SDK must rebuild the reply
  // from that chunk rather than append the replay onto a partial it kept.
  readonly resumeStreamIsReplay = true;

  async sendMessages(
    options: Parameters<ChatTransport<UIMessage>["sendMessages"]>[0],
  ) {
    const stream = await super.sendMessages(options);
    return stream.pipeThrough(createSmoothingTransform());
  }
}

/**
 * Build the `DefaultChatTransport` that wires `useChat` directly at the
 * Python backend's SSE endpoint (bypassing the Next.js serverless proxy to
 * avoid the Vercel 800 s function timeout on long-running tasks).
 *
 * Two closures are attached:
 *  - `prepareSendMessagesRequest` — POST new user turns (includes file_ids,
 *    mode, model).
 *  - `prepareReconnectToStreamRequest` — GET-resume existing turns from the
 *    beginning of the active Redis turn so AI SDK sees a complete stream
 *    envelope.
 */
export function createCopilotTransport({
  sessionId,
  copilotModelRef,
  tenantScopeRef,
}: CreateTransportArgs) {
  const baseUrl = `${environment.getAGPTServerBaseUrl()}/api/chat/sessions/${sessionId}/stream`;

  return new SmoothedCopilotChatTransport({
    api: baseUrl,
    // Tee the raw SSE into the stream converter's shadow, and in dev into the
    // token devtool, which reads the `: usage {...}` comments the SDK drops.
    fetch: keepRefusalStatus(
      holdBehindStops(
        sessionId,
        withRefusedScopeHandling(
          createShadowFetch(
            sessionId,
            isTokenDevtoolEnabled()
              ? createUsageCapturingFetch(sessionId)
              : undefined,
          ),
        ),
      ),
    ),
    prepareSendMessagesRequest: async ({ messages }) => ({
      body: streamRequestBody(
        sessionId,
        messages[messages.length - 1],
        copilotModelRef.current,
      ),
      headers: await getCopilotAuthHeaders(tenantScopeRef.current),
    }),
    prepareReconnectToStreamRequest: async () => {
      // Always replay from "0-0" (no ?last_chunk_id). AI SDK v5's
      // UIMessageStream parser throws UIMessageStreamError on any *-delta /
      // *-end whose matching *-start is missing from its *parser-local*
      // activeTextParts / activeReasoningParts state — and each
      // resumeStream() spawns a fresh parser, so a cursor-based resume
      // (which skips the envelope + *-start chunks that came before the
      // cursor) crashes on the first orphan delta. Replay overlap with the
      // in-memory `messages` is handled by `deduplicateMessages` on the
      // consumer side.
      return {
        api: baseUrl,
        headers: await getCopilotAuthHeaders(tenantScopeRef.current),
      };
    },
  });
}

/** The POST body for a new turn, whichever client sends it. */
// The SDK turns a non-OK response into a bare Error carrying only the body,
// so a refusal would read as an unexplained failure. Keep the status of the
// ones the chat answers: no plan (402), so the error banner can offer plans
// instead of "reload", a send refused while another reply runs (409), whose
// detail says when to send it again, and a refusal of work in the
// organization (403), lost or archived, which the banner says in the
// person's words.
function keepRefusalStatus(inner: typeof fetch): typeof fetch {
  return async (input, init) => {
    const response = await inner(input, init);
    if (response.status === 401 || response.status === 403) {
      const refusal = await response
        .clone()
        .json()
        .catch(() => null);
      signOutIfRefused(response.status, refusal);
      const organizationRefusal = organizationRefusalMessage(
        response.status,
        refusal,
      );
      if (organizationRefusal) {
        throw new ApiError(organizationRefusal, response.status, refusal);
      }
    }
    const isRefusedSend = response.status === 409 && init?.method === "POST";
    if (response.status !== 402 && !isRefusedSend) return response;
    const body = await response.json().catch(() => null);
    const detail = (body as { detail?: unknown } | null)?.detail;
    const fallback =
      response.status === 402
        ? "A plan is required to send"
        : "This message wasn't sent.";
    throw new ApiError(
      typeof detail === "string" ? detail : fallback,
      response.status,
      body,
    );
  };
}

export function streamRequestBody(
  sessionId: string,
  last: UIMessage,
  model: CopilotLlmModel | undefined,
) {
  const kickoffExpertId = getKickoffExpertIdFromMetadata(last.metadata);
  // Extract file_ids from FileUIPart entries on the message
  const fileIds = last.parts
    ?.filter((p): p is FileUIPart => p.type === "file")
    .map((p) => {
      // URL is like /api/proxy/api/workspace/files/{id}/download
      const match = p.url.match(/\/workspace\/files\/([^/]+)\//);
      return match?.[1];
    })
    .filter(Boolean) as string[] | undefined;
  // A folder is named for the model to open, never expanded into files,
  // so it travels as its own id list.
  const folderIds = last.parts?.flatMap((p) =>
    isWorkspaceFolderPart(p) ? [p.data.id] : [],
  );
  // ``message_id`` is the client idempotency key. The backend scopes it
  // to the authenticated user + session before using the result as the
  // persisted PK, so retransmits collide atomically without letting one
  // tenant preclaim another tenant's global ChatMessage id.
  //
  // Generated here (rather than in ``useSendMessage``) for two
  // reasons: (1) AI SDK's ``messageId`` arg on ``sendMessage`` is
  // "replace-existing-message" semantics — passing a fresh UUID
  // puts the SDK into edit-mode with no target and breaks
  // optimistic render. (2) ``prepareSendMessagesRequest`` is
  // called once per logical ``sendMessages`` call and the
  // prepared body is reused across SDK-internal retries, so a
  // single per-call UUID is exactly the stability we need.
  return {
    message: (
      last.parts?.map((p) => (p.type === "text" ? p.text : "")) ?? []
    ).join(""),
    is_user_message: last.role === "user",
    context: null,
    file_ids: fileIds && fileIds.length > 0 ? fileIds : null,
    folder_ids: folderIds && folderIds.length > 0 ? folderIds : null,
    model: model ?? null,
    // Supplying options forces uuid's
    // getRandomValues path. Unlike crypto.randomUUID,
    // getRandomValues is available on plain-HTTP LAN origins used
    // by the local single-container appliance.
    message_id: uuidv4({}),
    // Asks the reply to speak before it starts working. Text turns
    // send false and pay nothing for it.
    voice: isVoiceTurn(),
    expert_kickoff: kickoffExpertId !== null,
    ...optionalAutopilotMode(sessionId),
    ...optionalLlmEndpoint(sessionId),
  };
}

// Absent unless the user picked a mode, so a chat nobody touched keeps its own.
function optionalAutopilotMode(sessionId: string) {
  const mode = getAutopilotModeChoice(sessionId);
  return mode ? { autopilot_mode: mode } : {};
}

// Absent unless the user picked an endpoint, so a chat nobody touched keeps
// its own. Picking "Default" sends an explicit null, which resets the chat.
function optionalLlmEndpoint(sessionId: string) {
  const choice = getLlmEndpointChoice(sessionId);
  if (!choice) return {};
  return {
    llm_endpoint_id: choice.endpointId,
    llm_endpoint_model: choice.model,
  };
}

function isWorkspaceFolderPart(
  part: unknown,
): part is { type: string; data: { id: string } } {
  return (
    typeof part === "object" &&
    part !== null &&
    (part as { type?: unknown }).type === WORKSPACE_FOLDER_PART_TYPE
  );
}
