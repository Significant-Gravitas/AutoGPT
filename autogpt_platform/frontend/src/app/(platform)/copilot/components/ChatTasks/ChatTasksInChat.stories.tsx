import {
  getGetV2GetAnsweredReviewsWaitingToRunForChatSessionMockHandler,
  getGetV2GetPendingReviewsForChatSessionMockHandler,
} from "@/app/api/__generated__/endpoints/executions/executions.msw";
import { getListExpertIdentitiesMockHandler } from "@/app/api/__generated__/endpoints/experts/experts.msw";
import { getGetFeatureFlagsMockHandler } from "@/app/api/__generated__/endpoints/feature-flags/feature-flags.msw";
import {
  getGetTaskMockHandler,
  getListChatTasksMockHandler,
} from "@/app/api/__generated__/endpoints/tasks/tasks.msw";
import type { ChatTasksResponse } from "@/app/api/__generated__/models/chatTasksResponse";
import type { PendingHumanReviewModel } from "@/app/api/__generated__/models/pendingHumanReviewModel";
import { TooltipProvider } from "@/components/atoms/Tooltip/BaseTooltip";
import { useAuthStore } from "@/lib/auth/hooks/useAuthStore";
import type { Meta, StoryObj } from "@storybook/nextjs";
import { fn } from "storybook/test";
import { ChatMessagesContainer } from "../ChatMessagesContainer/ChatMessagesContainer";
import { CopilotChatActionsProvider } from "../CopilotChatActionsProvider/CopilotChatActionsProvider";
import {
  MAX,
  MAX_CHAT,
  MAX_LATER_ROWS,
  MAX_ROWS,
  OTTO_CHAT,
  OTTO_ROWS,
  ROSTER,
  storyReview,
  storyTask,
} from "./chatStoryFixtures";
import type { ChatRow } from "./rowFacts";

interface Args {
  sessionId: string;
  rows: ChatRow[];
}

function Chat({ sessionId, rows }: Args) {
  return (
    <TooltipProvider>
      <CopilotChatActionsProvider onSend={fn()} onBackendTurn={fn()}>
        {/* Undoes the preview's padding, so phones see the chat edge to edge. */}
        <div className="-m-8 flex h-screen flex-col bg-canvas">
          <ChatMessagesContainer
            messages={rows}
            status="ready"
            error={undefined}
            isLoading={false}
            isTurnSettling={false}
            sessionID={sessionId}
          />
        </div>
      </CopilotChatActionsProvider>
    </TooltipProvider>
  );
}

function handlers(
  tasks: ChatTasksResponse,
  reviews: PendingHumanReviewModel[] = [],
) {
  return [
    getGetFeatureFlagsMockHandler({
      flags: { "expert-tasks": true },
      configured: true,
    }),
    getListChatTasksMockHandler(tasks),
    getListExpertIdentitiesMockHandler(ROSTER),
    getGetV2GetPendingReviewsForChatSessionMockHandler(reviews),
    getGetV2GetAnsweredReviewsWaitingToRunForChatSessionMockHandler([]),
    getGetTaskMockHandler({
      ...storyTask({ status: "CANCELLED", live_status: "CANCELLED" }),
      events: [
        {
          id: "e1",
          kind: "cancelled",
          data: { reason: "untracked" },
          created_at: new Date(),
        },
      ],
    }),
  ];
}

const meta = {
  title: "Copilot/ChatTasks/In the chat",
  component: Chat,
  parameters: {
    layout: "fullscreen",
    docs: {
      description: {
        component:
          "The task card, the quoted update and the pointer card where the chat puts them, wired to a mocked tasks API. Tasks are on for these stories.",
      },
    },
  },
  args: { sessionId: MAX_CHAT, rows: MAX_ROWS },
  // Flags are read once the signed-in user is known.
  beforeEach() {
    useAuthStore.setState({ hasLoadedUser: true, isUserLoading: false });
    return () => useAuthStore.setState({ hasLoadedUser: false });
  },
} satisfies Meta<typeof Chat>;
export default meta;

type Story = StoryObj<typeof meta>;

export const Working: Story = {
  parameters: {
    msw: { handlers: handlers({ tasks: [storyTask()], pointers: [] }) },
  },
};

export const NeedsYou: Story = {
  name: "Your call, with the approval in the card",
  parameters: {
    msw: {
      handlers: handlers(
        {
          tasks: [
            storyTask({
              status: "NEEDS_YOU",
              live_status: "NEEDS_YOU",
              approvals: [
                {
                  review_id: storyReview().node_exec_id,
                  tool_call_id: "story-call",
                  waiting: true,
                },
              ],
            }),
          ],
          pointers: [],
        },
        [storyReview()],
      ),
    },
  },
};

export const DoneWithNextStep: Story = {
  parameters: {
    msw: {
      handlers: handlers({
        tasks: [
          storyTask({
            status: "DONE",
            live_status: "DONE",
            seen: true,
            steps: storyTask().steps?.map((step) => ({
              ...step,
              state: "done",
            })),
            result: { summary: "10 follow-ups sent. 3 people replied." },
            next_step: {
              ask: "Want me to check for replies every weekday?",
              button: "Yes, every weekday",
              title: "Check for replies",
              prompt: "Check for replies to the quote follow-ups",
              cron: "0 9 * * 1-5",
              state: "offered",
            },
          }),
        ],
        pointers: [],
      }),
    },
  },
};

export const QuotedUpdate: Story = {
  name: "An update after you moved on",
  args: { rows: MAX_LATER_ROWS },
  parameters: {
    msw: {
      handlers: handlers({
        tasks: [
          storyTask({
            result: { sent: 10 },
            approvals: [
              {
                review_id: "story-review",
                tool_call_id: "story-call",
                waiting: false,
              },
            ],
          }),
        ],
        pointers: [],
      }),
    },
  },
};

export const StoppedTracking: Story = {
  parameters: {
    msw: {
      handlers: handlers({
        tasks: [storyTask({ status: "CANCELLED", live_status: "CANCELLED" })],
        pointers: [],
      }),
    },
  },
};

export const HandedToMax: Story = {
  name: "Otto handed it to Max",
  args: { sessionId: OTTO_CHAT, rows: OTTO_ROWS },
  parameters: {
    msw: {
      handlers: handlers({
        tasks: [],
        pointers: [
          storyTask({
            title: "Follow up with yesterday's quote requests",
            from_session_id: OTTO_CHAT,
            origin: "HANDOFF",
            expert: MAX,
            standing: "Reading the 8 requests",
          }),
        ],
      }),
    },
  },
};

export const PlainChat: Story = {
  name: "A plain chat you can track",
  args: { sessionId: OTTO_CHAT, rows: OTTO_ROWS.slice(0, 2) },
  parameters: {
    msw: { handlers: handlers({ tasks: [], pointers: [] }) },
  },
};
