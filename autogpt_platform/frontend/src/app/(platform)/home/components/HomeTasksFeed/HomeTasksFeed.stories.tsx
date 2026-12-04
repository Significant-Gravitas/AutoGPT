import type { Meta, StoryObj } from "@storybook/nextjs";
import { delay, http, HttpResponse } from "msw";
import { fn } from "storybook/test";
import type { HomeFeed } from "@/app/api/__generated__/models/homeFeed";
import {
  busyDayFeed,
  firstVisitFeed,
  lotsWaitingFeed,
  quietDayFeed,
} from "./__fixtures__/feedMoments";
import { homeFeed } from "./__fixtures__/feeds";
import { HomeTasksFeed } from "./HomeTasksFeed";

function serve(feed: HomeFeed | null, status = 200) {
  return [
    http.get("/api/proxy/api/tasks/home", async () => {
      await delay(150);
      return feed
        ? HttpResponse.json(feed)
        : HttpResponse.json({ detail: "Not available" }, { status });
    }),
    http.post("/api/proxy/api/review/action", async () => {
      await delay(500);
      return HttpResponse.json({
        approved_count: 1,
        rejected_count: 0,
        failed_count: 0,
      });
    }),
    http.post("/api/proxy/api/tasks/:id/:action", () =>
      HttpResponse.json({}, { status: 200 }),
    ),
    http.post("/api/proxy/api/chat/sessions/:id/continue", () =>
      HttpResponse.json({ turn_id: "turn-1" }, { status: 202 }),
    ),
  ];
}

const meta: Meta<typeof HomeTasksFeed> = {
  title: "Home/HomeTasksFeed",
  component: HomeTasksFeed,
  tags: ["autodocs"],
  parameters: {
    layout: "fullscreen",
    docs: {
      description: {
        component:
          "Home under the message box with tasks on, wired: reads GET /api/tasks/home, maps the feed onto the cards and answers through the API. Each story serves a moment of the first-week prototype as the feed sends it.",
      },
    },
  },
  decorators: [
    (Story) => (
      <div className="-m-8 min-h-screen bg-canvas">
        <Story />
      </div>
    ),
  ],
  args: {
    canStartIdeas: true,
    onMessageExpert: fn(),
    suggestions: {
      isStored: true,
      allTasks: [],
      tasks: [],
      experts: [],
      expertsById: new Map(),
      isRosterLoaded: true,
      sendingId: null,
      sendTask: fn(),
      removeTask: fn(),
    },
  },
};

export default meta;
type Story = StoryObj<typeof HomeTasksFeed>;

export const LotsWaiting: Story = {
  parameters: { msw: { handlers: serve(lotsWaitingFeed) } },
};

export const BusyDay: Story = {
  parameters: { msw: { handlers: serve(busyDayFeed) } },
};

export const QuietDay: Story = {
  parameters: { msw: { handlers: serve(quietDayFeed) } },
};

export const FirstVisit: Story = {
  parameters: { msw: { handlers: serve(firstVisitFeed) } },
};

export const Clear: Story = {
  parameters: { msw: { handlers: serve(homeFeed()) } },
};

export const LoadFailed: Story = {
  parameters: { msw: { handlers: serve(null, 500) } },
};
