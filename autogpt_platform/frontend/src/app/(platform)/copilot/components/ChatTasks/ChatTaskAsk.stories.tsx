import type { TaskView } from "@/app/api/__generated__/models/taskView";
import { useAuthStore } from "@/lib/auth/hooks/useAuthStore";
import type { Meta, StoryObj } from "@storybook/nextjs";
import { delay, http, HttpResponse } from "msw";
import { ChatStory } from "./ChatTasksInChat.stories";
import { storyHandlers } from "./chatStoryHandlers";
import {
  MAX_CHAT,
  MAX_LATER_ROWS,
  MAX_ROWS,
  STORY_PEOPLE,
  storyReview,
  storyTask,
} from "./chatStoryFixtures";

const REVIEWS_URL = "/api/proxy/api/review/session/:chatSessionId";
const REVIEWS = STORY_PEOPLE.map((person) => storyReview(person));

/** Max waits for the person's OK on the follow-ups. */
function waiting(overrides: Partial<TaskView> = {}) {
  return storyTask({
    status: "NEEDS_YOU",
    live_status: "NEEDS_YOU",
    waiting_on: "OK to send these 3 quote follow-ups?",
    approvals: REVIEWS.map((review) => ({
      review_id: review.node_exec_id,
      tool_call_id: String(
        (review.payload as Record<string, unknown>).tool_call_id,
      ),
      waiting: true,
    })),
    ...overrides,
  });
}

const meta = {
  title: "Copilot/ChatTasks/Your call",
  component: ChatStory,
  parameters: {
    layout: "fullscreen",
    docs: {
      description: {
        component:
          "A task card that waits for the person's OK: the ask in a line, its approvals in the card under the task's name, buttons that say what will happen, and its loading, failed and already-answered states. Tasks are on for these stories.",
      },
    },
  },
  args: { sessionId: MAX_CHAT, rows: MAX_ROWS, owner: "max" },
  beforeEach() {
    useAuthStore.setState({ hasLoadedUser: true, isUserLoading: false });
    return () => useAuthStore.setState({ hasLoadedUser: false });
  },
} satisfies Meta<typeof ChatStory>;
export default meta;

type Story = StoryObj<typeof meta>;

export const NeedsYou: Story = {
  name: "Your call, with the ask in the card",
  parameters: {
    msw: {
      handlers: storyHandlers({ tasks: [waiting()], pointers: [] }, REVIEWS),
    },
  },
};

export const AskAboveTheEnd: Story = {
  name: "Your call, with the chat gone on below",
  args: { rows: MAX_LATER_ROWS.slice(0, 4) },
  parameters: {
    msw: {
      handlers: storyHandlers({ tasks: [waiting()], pointers: [] }, REVIEWS),
    },
  },
};

export const AskLoading: Story = {
  name: "Your call, while its approvals load",
  parameters: {
    msw: {
      handlers: storyHandlers(
        { tasks: [waiting()], pointers: [] },
        http.get(REVIEWS_URL, async () => {
          await delay("infinite");
          return HttpResponse.json([]);
        }),
      ),
    },
  },
};

export const AskFailed: Story = {
  name: "Your call, when its approvals fail to load",
  parameters: {
    msw: {
      handlers: storyHandlers(
        { tasks: [waiting()], pointers: [] },
        http.get(REVIEWS_URL, () =>
          HttpResponse.json({ detail: "Unavailable" }, { status: 500 }),
        ),
      ),
    },
  },
};

export const AskAlreadyAnswered: Story = {
  name: "Your call, already answered on Home",
  parameters: {
    msw: {
      handlers: storyHandlers({ tasks: [waiting()], pointers: [] }, []),
    },
  },
};
