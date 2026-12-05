import type { Meta, StoryObj } from "@storybook/nextjs";
import { delay, http, HttpResponse } from "msw";
import { fn } from "storybook/test";
import type { HomeFeed } from "@/app/api/__generated__/models/homeFeed";
import { TooltipProvider } from "@/components/atoms/Tooltip/BaseTooltip";
import {
  attentionOnlyFeed,
  attentionUnderCardFeed,
  emailsAnsweredElsewhereFeed,
  longChoicesFeed,
  nextStepFeed,
  oneEmailAnsweredElsewhereFeed,
  questionWithChoicesFeed,
  stuckPartWayFeed,
} from "./__fixtures__/feedEdges";
import {
  busyDayFeed,
  firstVisitFeed,
  lotsWaitingFeed,
  quietDayFeed,
} from "./__fixtures__/feedMoments";
import {
  asIfNow,
  trialEmptyWeekFeed,
  trialWeekFeed,
  trialWeekWithCardFeed,
} from "./__fixtures__/feedReceipt";
import {
  trialFirstTaskWaitingFeed,
  trialLongWeekFeed,
  trialUnderWayFeed,
} from "./__fixtures__/feedReceiptStates";
import { homeFeed } from "./__fixtures__/feeds";
import { HomeTasksFeed } from "./HomeTasksFeed";

interface Answers {
  /** What the review endpoint answers, after half a second. */
  review?: { status: number; body?: object };
  /** What "Try that step again" gets from the chat. */
  retry?: { status: number; body?: object };
  /** What a next step's answer gets, and after how long. */
  nextStep?: { status: number; body?: object; wait?: number };
  /** The feed a second read serves (after an answer met another one). */
  reread?: HomeFeed;
}

function serve(feed: HomeFeed | null, status = 200, answers: Answers = {}) {
  let reads = 0;
  const reply = ({
    status = 200,
    body = {},
  }: {
    status?: number;
    body?: object;
  }) => HttpResponse.json(body, { status });
  return [
    http.get("/api/proxy/api/tasks/home", async () => {
      await delay(150);
      reads += 1;
      const served = reads > 1 && answers.reread ? answers.reread : feed;
      return served
        ? HttpResponse.json(served)
        : HttpResponse.json({ detail: "Not available" }, { status });
    }),
    http.post("/api/proxy/api/review/action", async () => {
      await delay(500);
      return reply(
        answers.review ?? {
          body: { approved_count: 1, rejected_count: 0, failed_count: 0 },
        },
      );
    }),
    http.post("/api/proxy/api/tasks/:id/next-step", async () => {
      await delay(answers.nextStep?.wait ?? 500);
      return reply(answers.nextStep ?? { body: {} });
    }),
    http.post("/api/proxy/api/tasks/:id/:action", () =>
      HttpResponse.json({}, { status: 200 }),
    ),
    http.post("/api/proxy/api/chat/sessions/:id/continue", async () => {
      await delay(400);
      return reply(
        answers.retry ?? { status: 202, body: { turn_id: "turn-1" } },
      );
    }),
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
      <TooltipProvider>
        <div className="-m-8 min-h-screen bg-canvas">
          <Story />
        </div>
      </TooltipProvider>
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

/** The prototype's question with choices: what the pick decides on sits
 *  beside them (above them on a phone). */
export const QuestionWithChoices: Story = {
  parameters: { msw: { handlers: serve(questionWithChoicesFeed) } },
};

/** Long, unbroken choices wrap inside their buttons at 360 px. */
export const QuestionWithLongChoices: Story = {
  parameters: {
    msw: { handlers: serve(longChoicesFeed) },
    viewport: { defaultViewport: "mobile1" },
  },
};

export const QuietDay: Story = {
  parameters: { msw: { handlers: serve(quietDayFeed) } },
};

export const FirstVisit: Story = {
  parameters: { msw: { handlers: serve(firstVisitFeed) } },
};

/** The trial ends tomorrow: the week as a receipt before the card is
 *  charged, "Keep my team", and "Change plan or cancel" in plain sight. */
export const TrialEnds: Story = {
  parameters: { msw: { handlers: serve(asIfNow(trialWeekFeed)) } },
};

/** The trial ends tomorrow and nothing was done: one task to start now,
 *  and the way to cancel. */
export const TrialEndsEmptyWeek: Story = {
  parameters: { msw: { handlers: serve(asIfNow(trialEmptyWeekFeed)) } },
};

/** An email waits behind the receipt: the heading says so, and "Show what
 *  needs you" lets it through for this visit. */
export const TrialEndsWithWaiting: Story = {
  parameters: { msw: { handlers: serve(asIfNow(trialWeekWithCardFeed)) } },
};

/** More than the card shows: "See all" opens the trial's own lists. */
export const TrialEndsLongWeek: Story = {
  parameters: { msw: { handlers: serve(asIfNow(trialLongWeekFeed)) } },
};

/** Nothing finished, but a task is under way: no second task, and "Keep
 *  my team" lets Home carry on. */
export const TrialEndsUnderWay: Story = {
  parameters: { msw: { handlers: serve(asIfNow(trialUnderWayFeed)) } },
};

/** Nothing finished, and the first task waits on an approval: the heading
 *  names who waits, no second task, and "Show what needs you". */
export const TrialEndsFirstTaskWaiting: Story = {
  parameters: {
    msw: { handlers: serve(asIfNow(trialFirstTaskWaitingFeed)) },
  },
};

export const Clear: Story = {
  parameters: { msw: { handlers: serve(homeFeed()) } },
};

export const LoadFailed: Story = {
  parameters: { msw: { handlers: serve(null, 500) } },
};

/** "Send all 10" fails: the card stays, says so where the buttons are, and
 *  gives focus back to the button for another try. */
export const AnswerFails: Story = {
  parameters: {
    msw: {
      handlers: serve(lotsWaitingFeed, 200, {
        review: { status: 500, body: { detail: "Something went wrong" } },
      }),
    },
  },
};

/** The ten emails were answered in the chat first: Home reads the feed
 *  again, says "Answered elsewhere" and moves on. */
export const AnsweredElsewhere: Story = {
  parameters: {
    msw: {
      handlers: serve(lotsWaitingFeed, 200, {
        review: { status: 409, body: { detail: "Already answered" } },
        reread: emailsAnsweredElsewhereFeed,
      }),
    },
  },
};

/** One of the ten was answered in the chat: the rest stay to answer. */
export const PartlyAnsweredElsewhere: Story = {
  parameters: {
    msw: {
      handlers: serve(lotsWaitingFeed, 200, {
        review: {
          status: 400,
          body: {
            detail:
              "Review f0 was already processed with status APPROVED, cannot change to REJECTED",
          },
        },
        reread: oneEmailAnsweredElsewhereFeed,
      }),
    },
  },
};

/** A stuck task that got part of the way, whose chat can't pick up. */
export const StuckRetryRefused: Story = {
  parameters: {
    msw: {
      handlers: serve(stuckPartWayFeed, 200, {
        retry: { status: 409, body: { detail: "not_resumable" } },
      }),
    },
  },
};

/** A result's next step, slow to answer: the button waits. */
export const NextStepOnItsWay: Story = {
  parameters: {
    msw: {
      handlers: serve(nextStepFeed, 200, {
        nextStep: { status: 200, body: {}, wait: 30_000 },
      }),
    },
  },
};

/** A result's next step that can't start: its Expert left the team. */
export const NextStepRefused: Story = {
  parameters: {
    msw: {
      handlers: serve(nextStepFeed, 200, {
        nextStep: {
          status: 409,
          body: { detail: "That Expert is no longer on the team." },
        },
      }),
    },
  },
};

/** Rows no card asks, under a task card: "Also needs you". */
export const AlsoNeedsYou: Story = {
  parameters: { msw: { handlers: serve(attentionUnderCardFeed) } },
};

/** The same rows with no card above them: "Needs you". */
export const OnlyRowsNeedYou: Story = {
  parameters: { msw: { handlers: serve(attentionOnlyFeed) } },
};
