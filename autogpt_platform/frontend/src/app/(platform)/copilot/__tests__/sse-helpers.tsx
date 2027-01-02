import {
  getGetV2GetCopilotUsageMockHandler200,
  getGetV2GetPendingMessagesMockHandler200,
  getGetV2GetSessionMockHandler200,
  getPostV2CancelSessionTaskMockHandler200,
} from "@/app/api/__generated__/endpoints/chat/chat.msw";
import { getGetSubscriptionStatusMockHandler200 } from "@/app/api/__generated__/endpoints/credits/credits.msw";
import { getGetTrialsGetTrialStatusMockHandler200 } from "@/app/api/__generated__/endpoints/trials/trials.msw";
import { ProActivationProvider } from "@/services/pro-activation/ProActivationProvider";
import type { SessionDetailResponse } from "@/app/api/__generated__/models/sessionDetailResponse";
import { TooltipProvider } from "@/components/atoms/Tooltip/BaseTooltip";
import { BackendAPIProvider } from "@/lib/autogpt-server-api/context";
import { server } from "@/mocks/mock-server";
import OnboardingProvider from "@/providers/onboarding/onboarding-provider";
import { streamSseResponse } from "@/tests/integrations/copilot-sse";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import type { UIMessageChunk } from "ai";
import { http, type HttpHandler } from "msw";
import { parseAsString, useQueryState } from "nuqs";
import { NuqsTestingAdapter } from "nuqs/adapters/testing";
import { ReactElement, ReactNode, StrictMode, useState } from "react";
import { expect } from "vitest";
import { CopilotChatHost } from "../CopilotChatHost";
import { resetCopilotChatRegistry } from "../copilotChatRegistry";
import { resetStarToastCounts } from "../helpers/githubStarToast";
import { useReturnedMessagesStore } from "../returnedMessages";
import { resetTurnRuntimes } from "../stream/turnRuntime";

export const TEST_BACKEND_BASE_URL = "http://localhost:18006";
export const TEST_SESSION_ID = "test-session-stream-1";

/** The two chat streams a test can drive: the AI SDK's, the default, and the
 *  turn runtime behind `copilot-stream-runtime`. */
export const STREAM_PATHS = ["AI SDK", "stream runtime"] as const;
export type StreamPath = (typeof STREAM_PATHS)[number];
export const STREAM_RUNTIME_FLAG = "copilot-stream-runtime";

/** Both paths keep a per-session runtime in a module-level map; the GitHub
 *  star toast keeps the prompts it has counted in one too. */
export function resetChatRuntimes() {
  useReturnedMessagesStore.setState({ messages: {} });
  resetCopilotChatRegistry();
  resetTurnRuntimes();
  resetStarToastCounts();
}

export interface SessionOverride {
  active_stream?: SessionDetailResponse["active_stream"];
  messages?: SessionDetailResponse["messages"];
  has_more_messages?: boolean;
  chat_status?: string;
  expert_id?: string | null;
  metadata?: SessionDetailResponse["metadata"];
  background_pending?: boolean;
}

/**
 * Override the default Orval session-GET handler with a clean, fully-controlled
 * session — empty messages, no active stream — so each test starts from a
 * deterministic baseline. Random faker fields are replaced with stable values.
 */
export function sessionHandler(opts: SessionOverride = {}) {
  return getGetV2GetSessionMockHandler200(sessionDetail(opts));
}

export function sessionDetail(opts: SessionOverride = {}) {
  return {
    id: TEST_SESSION_ID,
    created_at: "2026-05-13T00:00:00Z",
    updated_at: "2026-05-13T00:00:00Z",
    user_id: "test-user",
    chat_status: opts.chat_status ?? "idle",
    messages: opts.messages ?? [],
    has_more_messages: opts.has_more_messages ?? false,
    oldest_sequence: null,
    active_stream: opts.active_stream ?? null,
    metadata: opts.metadata ?? { dry_run: false, builder_graph_id: null },
    expert_id: opts.expert_id ?? null,
    background_pending: opts.background_pending ?? false,
  } satisfies SessionDetailResponse;
}

/**
 * Multi-call POST handler for the CoPilot stream URL. Each request consumes
 * the next entry in `chunksPerTurn`; after the array is exhausted the last
 * entry is replayed for every subsequent request. Lets a single test exercise
 * back-to-back turns in the same session.
 */
export function copilotStreamSequenceHandler({
  baseUrl,
  sessionId,
  chunksPerTurn,
}: {
  baseUrl: string;
  sessionId: string;
  chunksPerTurn: UIMessageChunk[][];
}): HttpHandler {
  let turn = 0;
  return http.post(
    `${baseUrl}/api/chat/sessions/${sessionId}/stream`,
    ({ request }) => {
      const chunks =
        chunksPerTurn[turn] ?? chunksPerTurn[chunksPerTurn.length - 1];
      turn += 1;
      return streamSseResponse(chunks, { abortSignal: request.signal });
    },
  );
}

export function createTestQueryClient() {
  return new QueryClient({ defaultOptions: { queries: { retry: false } } });
}

function Wrapper({
  children,
  searchParams,
  hasMemory,
  queryClient: givenClient,
}: {
  children: ReactNode;
  searchParams: string;
  hasMemory: boolean;
  queryClient?: QueryClient;
}) {
  const [queryClient] = useState(() => givenClient ?? createTestQueryClient());
  return (
    <QueryClientProvider client={queryClient}>
      <NuqsTestingAdapter searchParams={searchParams} hasMemory={hasMemory}>
        <BackendAPIProvider>
          <OnboardingProvider>
            <TooltipProvider>
              <ProActivationProvider>{children}</ProActivationProvider>
            </TooltipProvider>
          </OnboardingProvider>
        </BackendAPIProvider>
      </NuqsTestingAdapter>
    </QueryClientProvider>
  );
}

/** Keyed by session as `CopilotPage` mounts it, so creating one remounts it. */
function SessionKeyedHost() {
  const [sessionId] = useQueryState("sessionId", parseAsString);
  return (
    <CopilotChatHost
      key={`chat-host-${sessionId ?? "new"}`}
      droppedFiles={[]}
      onDroppedFilesConsumed={() => {}}
    />
  );
}

/**
 * Render `<CopilotChatHost />` with a pre-set `sessionId` in URL state and
 * neutral overrides for the chat-adjacent endpoints (session, usage, pending
 * messages). The default Orval mocks return random faker data that flips the
 * input into "limit reached" or injects ghost queued chips, so we pin them.
 */
export function renderHost(
  opts: {
    sessionOverride?: SessionOverride;
    searchParams?: string;
    /** Follow-ups the backend still holds in the session's pending buffer. */
    pendingMessages?: string[];
    /** Replaces the default session GET, e.g. to answer it with an error. */
    sessionResponse?: HttpHandler;
    /** Mount under React Strict Mode, as the dev server does: every effect
     *  runs twice on mount, so load-time requests fire twice. */
    strictMode?: boolean;
    /** Start with no session, as a new chat does: the first send creates
     *  one, and the host remounts under it. */
    newChat?: boolean;
    /** Renders this instead of the chat host, e.g. the whole page when a test
     *  needs what the page mounts beside the chat. */
    ui?: ReactElement;
    /** Pass one to read what its queries are doing. */
    queryClient?: QueryClient;
  } = {},
) {
  server.use(
    opts.sessionResponse ?? sessionHandler(opts.sessionOverride),
    getGetV2GetCopilotUsageMockHandler200({
      daily: {
        percent_used: 0,
        resets_at: new Date("2026-05-14T00:00:00Z"),
      },
      weekly: {
        percent_used: 0,
        resets_at: new Date("2026-05-20T00:00:00Z"),
      },
      tier: "PRO",
      reset_cost: 0,
    }),
    getGetSubscriptionStatusMockHandler200({
      tier: "PRO",
      monthly_cost: 5000,
      tier_costs: { PRO: 5000, MAX: 32000 },
      proration_credit_cents: 0,
    }),
    getGetTrialsGetTrialStatusMockHandler200({
      active: false,
      converted: true,
      eligible: false,
      offer: null,
      ends_at: null,
      status: "active",
    }),
    getGetV2GetPendingMessagesMockHandler200({
      count: opts.pendingMessages?.length ?? 0,
      messages: opts.pendingMessages ?? [],
    }),
    // useCopilotStop POSTs here when the user clicks Stop. The default
    // Orval handler returns random faker fields; pin to a deterministic
    // success so the stop path neither triggers the destructive "Could
    // not stop the task" toast nor the "Stop may take a moment" toast
    // (which would render extra DOM and risk flaky assertions).
    getPostV2CancelSessionTaskMockHandler200({
      cancelled: true,
      reason: null,
    }),
  );
  const host =
    opts.ui ??
    (opts.newChat ? (
      <SessionKeyedHost />
    ) : (
      <CopilotChatHost droppedFiles={[]} onDroppedFilesConsumed={() => {}} />
    ));
  const searchParams =
    opts.searchParams ?? (opts.newChat ? "" : `?sessionId=${TEST_SESSION_ID}`);
  return render(opts.strictMode ? <StrictMode>{host}</StrictMode> : host, {
    wrapper: ({ children }) => (
      <Wrapper
        searchParams={searchParams}
        hasMemory={!!opts.newChat}
        queryClient={opts.queryClient}
      >
        {children}
      </Wrapper>
    ),
  });
}

/**
 * The textarea is disabled while the session GET is loading. Block until it's
 * enabled before driving userEvent — otherwise keystrokes are silently
 * swallowed and the test times out on findByText with no useful trace.
 */
export async function waitForInputReady() {
  await waitFor(() => {
    const input = screen.getByLabelText(
      /chat message input/i,
    ) as HTMLTextAreaElement;
    expect(input.disabled).toBe(false);
  });
}

export async function typeAndSend(text: string) {
  await waitForInputReady();
  const user = userEvent.setup();
  const input = screen.getByLabelText(/chat message input/i);
  await user.type(input, text);
  await user.click(screen.getByRole("button", { name: /submit/i }));
}

/** Stop ignores taps for a moment after it appears; wait until it takes one. */
export async function clickStop() {
  const user = userEvent.setup();
  const stop = await screen.findByRole("button", { name: "Stop" });
  await waitFor(() => expect(stop.hasAttribute("disabled")).toBe(false), {
    timeout: 3000,
  });
  await user.click(stop);
}
