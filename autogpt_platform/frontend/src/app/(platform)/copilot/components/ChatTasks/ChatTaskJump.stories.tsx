import { useAuthStore } from "@/lib/auth/hooks/useAuthStore";
import type { Meta, StoryObj } from "@storybook/nextjs";
import { expect, userEvent, waitFor, within } from "storybook/test";
import { JUMP_ATTRIBUTE } from "../ExpertTaskCard/jumpHighlight";
import { ChatStory } from "./ChatTasksInChat.stories";
import { storyHandlers } from "./chatStoryHandlers";
import { MAX_CHAT, MAX_LATER_ROWS, storyTask } from "./chatStoryFixtures";

const TITLE = "Follow up on 10 open quotes";
const LINK = "#task-story-task";

const handlers = storyHandlers({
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
});

/** The card is on screen, marked by its outline (not hidden under its own
 *  shadow), and stays there after the chat settles. */
async function expectMarkedInView(canvasElement: HTMLElement) {
  const canvas = within(canvasElement);
  const card = await canvas.findByRole(
    "article",
    { name: TITLE },
    { timeout: 10_000 },
  );
  await waitFor(() => expect(card.getAttribute(JUMP_ATTRIBUTE)).toBe("on"), {
    timeout: 5_000,
  });
  const style = getComputedStyle(card);
  await expect(style.outlineStyle).toBe("solid");
  await expect(style.outlineColor).not.toMatch(/rgba\(0, 0, 0, 0\)/);
  // Long enough for the chat to have pulled back to its end, if it would.
  await new Promise((resolve) => setTimeout(resolve, 800));
  const scroller = canvas.getByRole("log").firstElementChild as HTMLElement;
  const view = scroller.getBoundingClientRect();
  const box = card.getBoundingClientRect();
  await expect(box.top).toBeGreaterThanOrEqual(view.top - 1);
  await expect(box.top).toBeLessThan(view.bottom - 40);
}

const meta = {
  title: "Copilot/ChatTasks/Jump to a task",
  component: ChatStory,
  parameters: {
    layout: "fullscreen",
    msw: { handlers },
    docs: {
      description: {
        component:
          "Getting to a task's card: a link from Home or an email (`#task-<id>`), and the quote above a later update. The page scrolls there, stays there, and marks the card for a moment. Each story checks the card ends on screen with a visible mark.",
      },
    },
  },
  args: { sessionId: MAX_CHAT, rows: MAX_LATER_ROWS, owner: "max" },
  beforeEach() {
    useAuthStore.setState({ hasLoadedUser: true, isUserLoading: false });
    return () => useAuthStore.setState({ hasLoadedUser: false });
  },
} satisfies Meta<typeof ChatStory>;
export default meta;

type Story = StoryObj<typeof meta>;

export const OpenedFromALink: Story = {
  name: "Opened from Home or an email",
  beforeEach() {
    window.location.hash = LINK;
    return () => {
      window.location.hash = "";
    };
  },
  play: async ({ canvasElement }) => {
    await expectMarkedInView(canvasElement);
  },
};

export const PickedTheQuote: Story = {
  name: "Picking the quote above an update",
  play: async ({ canvasElement }) => {
    const canvas = within(canvasElement);
    const quote = await canvas.findByTestId("task-quote", undefined, {
      timeout: 10_000,
    });
    await userEvent.click(quote);
    await expectMarkedInView(canvasElement);
  },
};
