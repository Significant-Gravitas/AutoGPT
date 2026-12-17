import { TooltipProvider } from "@/components/atoms/Tooltip/BaseTooltip";
import { useAuthStore } from "@/lib/auth/hooks/useAuthStore";
import type { Meta, StoryObj } from "@storybook/nextjs";
import { fn } from "storybook/test";
import type { ExpertIdentity } from "../../useExpertMap";
import { ChatMessagesContainer } from "../ChatMessagesContainer/ChatMessagesContainer";
import { CopilotChatActionsProvider } from "../CopilotChatActionsProvider/CopilotChatActionsProvider";
import { storyHandlers } from "./chatStoryHandlers";
import type { ChatRow } from "./rowFacts";
import {
  MAX,
  MAX_CHAT,
  MAX_LATER_ROWS,
  MAX_ROWS,
  OTTO_CHAT,
  OTTO_ROWS,
  storyTask,
} from "./chatStoryFixtures";

export interface ChatStoryArgs {
  sessionId: string;
  rows: ChatRow[];
  /** Whose chat it is; Otto's when left out. */
  owner?: "max";
}

const MAX_IDENTITY: ExpertIdentity = {
  id: MAX.id,
  name: MAX.name,
  avatarUrl: MAX.avatar_url,
  role: MAX.role,
  jobTitle: "Sales Development Rep",
  isArchived: false,
  readOnlyReason: null,
};

export function ChatStory({ sessionId, rows, owner }: ChatStoryArgs) {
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
            expertIdentity={owner === "max" ? MAX_IDENTITY : null}
          />
        </div>
      </CopilotChatActionsProvider>
    </TooltipProvider>
  );
}

const meta = {
  title: "Copilot/ChatTasks/In the chat",
  component: ChatStory,
  parameters: {
    layout: "fullscreen",
    docs: {
      description: {
        component:
          "The task card, the quoted update and the pointer card where the chat puts them, wired to a mocked tasks API. Tasks are on for these stories.",
      },
    },
  },
  args: { sessionId: MAX_CHAT, rows: MAX_ROWS, owner: "max" },
  // The chat the other task stories render in, shared from here.
  excludeStories: ["ChatStory"],
  // Flags are read once the signed-in user is known.
  beforeEach() {
    useAuthStore.setState({ hasLoadedUser: true, isUserLoading: false });
    return () => useAuthStore.setState({ hasLoadedUser: false });
  },
} satisfies Meta<typeof ChatStory>;
export default meta;

type Story = StoryObj<typeof meta>;

export const Working: Story = {
  parameters: {
    msw: { handlers: storyHandlers({ tasks: [storyTask()], pointers: [] }) },
  },
};

export const DoneWithNextStep: Story = {
  parameters: {
    msw: {
      handlers: storyHandlers({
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
      handlers: storyHandlers({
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
      handlers: storyHandlers({
        tasks: [
          storyTask({
            status: "CANCELLED",
            live_status: "CANCELLED",
            cancel_reason: "untracked",
          }),
        ],
        pointers: [],
      }),
    },
  },
};

export const HandedToMax: Story = {
  name: "Otto handed it to Max",
  args: { sessionId: OTTO_CHAT, rows: OTTO_ROWS, owner: undefined },
  parameters: {
    msw: {
      handlers: storyHandlers({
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
  name: "A question stays a chat",
  args: { sessionId: OTTO_CHAT, rows: OTTO_ROWS.slice(0, 2), owner: undefined },
  parameters: {
    msw: { handlers: storyHandlers({ tasks: [], pointers: [] }) },
  },
};
