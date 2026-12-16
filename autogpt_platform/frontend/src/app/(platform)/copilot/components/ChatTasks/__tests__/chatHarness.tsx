import {
  getGetV2GetAnsweredReviewsWaitingToRunForChatSessionMockHandler,
  getGetV2GetPendingReviewsForChatSessionMockHandler,
} from "@/app/api/__generated__/endpoints/executions/executions.msw";
import { getListExpertIdentitiesMockHandler } from "@/app/api/__generated__/endpoints/experts/experts.msw";
import { getListChatTasksMockHandler } from "@/app/api/__generated__/endpoints/tasks/tasks.msw";
import type { ChatTasksResponse } from "@/app/api/__generated__/models/chatTasksResponse";
import type { PendingHumanReviewModel } from "@/app/api/__generated__/models/pendingHumanReviewModel";
import { server } from "@/mocks/mock-server";
import { render } from "@/tests/integrations/test-utils";
import type { QueryClient } from "@tanstack/react-query";
import type { ComponentProps } from "react";
import { vi } from "vitest";
import { ChatMessagesContainer } from "../../ChatMessagesContainer/ChatMessagesContainer";
import { CopilotChatActionsProvider } from "../../CopilotChatActionsProvider/CopilotChatActionsProvider";
import type { ChatRow } from "../rowFacts";
import { SESSION } from "./fixtures";

// The chat as the task tests see it: the real transcript, cards and queue,
// with the scroll shell, message bodies and flags stubbed.

export { flags, scrollAreaScrolls, scrollLog, scrolledTo } from "./chatMocks";

export const tasksRequests: string[] = [];

export const chatActions = {
  onSend: vi.fn(),
  onBackendTurn: vi.fn(),
};

interface ServeArgs {
  tasks?: ChatTasksResponse | (() => ChatTasksResponse);
  reviews?: PendingHumanReviewModel[];
}

/** Answers the chat's task list (recording each ask), its approval queue
 *  and the team roster. */
export function serveChat({ tasks, reviews = [] }: ServeArgs = {}) {
  tasksRequests.length = 0;
  server.use(
    getListChatTasksMockHandler(({ request }) => {
      tasksRequests.push(new URL(request.url).pathname);
      const body = typeof tasks === "function" ? tasks() : tasks;
      return body ?? { tasks: [], pointers: [], email_reachable: true };
    }),
    getGetV2GetPendingReviewsForChatSessionMockHandler(reviews),
    getGetV2GetAnsweredReviewsWaitingToRunForChatSessionMockHandler([]),
    getListExpertIdentitiesMockHandler([
      {
        id: "expert-max",
        name: "Max",
        role: "Sales",
        job_title: null,
        avatar_url: null,
        color: null,
        is_archived: false,
        created_at: new Date("2026-12-01T00:00:00Z"),
      },
      {
        id: "expert-sam",
        name: "Sam",
        role: "Ops",
        job_title: null,
        avatar_url: null,
        color: null,
        is_archived: false,
        created_at: new Date("2026-12-01T00:00:00Z"),
      },
    ]),
  );
}

type ContainerProps = ComponentProps<typeof ChatMessagesContainer>;

export function chatProps(
  messages: ChatRow[],
  overrides: Partial<ContainerProps> = {},
): ContainerProps {
  return {
    messages,
    status: "ready",
    error: undefined,
    isLoading: false,
    sessionID: SESSION,
    isTurnSettling: false,
    ...overrides,
  };
}

interface RenderOptions {
  queryClient?: QueryClient;
  /** A side panel (the team page's drawer, the builder's and memory's
   *  chats) sends messages but cannot follow a turn the server starts. */
  sidePanel?: boolean;
}

export function renderChat(
  messages: ChatRow[],
  overrides: Partial<ContainerProps> = {},
  { queryClient, sidePanel = false }: RenderOptions = {},
) {
  const onBackendTurn = sidePanel ? undefined : chatActions.onBackendTurn;
  const view = render(
    <CopilotChatActionsProvider
      onSend={chatActions.onSend}
      onBackendTurn={onBackendTurn}
    >
      <ChatMessagesContainer {...chatProps(messages, overrides)} />
    </CopilotChatActionsProvider>,
    { queryClient },
  );
  function rerenderChat(
    nextMessages: ChatRow[],
    nextOverrides: Partial<ContainerProps> = {},
  ) {
    view.rerender(
      <CopilotChatActionsProvider
        onSend={chatActions.onSend}
        onBackendTurn={onBackendTurn}
      >
        <ChatMessagesContainer
          {...chatProps(nextMessages, { ...overrides, ...nextOverrides })}
        />
      </CopilotChatActionsProvider>,
    );
  }
  return { ...view, rerenderChat };
}
