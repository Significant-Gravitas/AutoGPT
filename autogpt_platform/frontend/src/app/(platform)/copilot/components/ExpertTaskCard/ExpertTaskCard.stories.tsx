import { Button } from "@/components/atoms/Button/Button";
import { Text } from "@/components/atoms/Text/Text";
import { TooltipProvider } from "@/components/atoms/Tooltip/BaseTooltip";
import type { Meta, StoryObj } from "@storybook/nextjs";
import { useEffect, useState } from "react";
import { fn } from "storybook/test";
import { ExpertTaskCard } from "./ExpertTaskCard";
import {
  BERLIN_RESULT,
  BERLIN_TITLE,
  MAX,
  QUOTES_TITLE,
  TEAMMATES,
  berlinSteps,
  quoteSteps,
} from "./storyFixtures";

const meta = {
  title: "Copilot/ExpertTaskCard",
  component: ExpertTaskCard,
  tags: ["autodocs"],
  parameters: {
    layout: "fullscreen",
    docs: {
      description: {
        component:
          "The task card in the chat of the Expert doing the task: who has it, its status as a dot and a grey word (Scheduled, Stuck and Cancelled with a line of their own), the to-do list, the ask, what was decided, the result and one next step. Presentational: props in, callbacks out.",
      },
    },
  },
  decorators: [
    (Story) => (
      <TooltipProvider>
        <div className="mx-auto w-full max-w-3xl">
          <Story />
        </div>
      </TooltipProvider>
    ),
  ],
  args: {
    title: BERLIN_TITLE,
    expert: MAX,
    teammates: TEAMMATES,
    onReassign: fn(),
    onStopTracking: fn(),
    onRetry: fn(),
    onOpenFile: fn(),
    onAcceptNextStep: fn(),
    onDeclineNextStep: fn(),
  },
} satisfies Meta<typeof ExpertTaskCard>;
export default meta;

type Story = StoryObj<typeof meta>;

export const Working: Story = {
  args: {
    status: "working",
    steps: berlinSteps(1),
    currentLine: "Checking each one works with print or framing",
  },
};

/** The live overlay ticks a step every 1.6 seconds, then the task finishes. */
export const WorkingStepsTicking: Story = {
  args: { status: "working", steps: berlinSteps(0) },
  render: function Ticking(args) {
    const [done, setDone] = useState(0);
    useEffect(() => {
      const timer = setInterval(
        () => setDone((n) => (n >= 4 ? 0 : n + 1)),
        1600,
      );
      return () => clearInterval(timer);
    }, []);
    const finished = done >= 4;
    return (
      <ExpertTaskCard
        {...args}
        status={finished ? "done" : "working"}
        steps={berlinSteps(done)}
        result={finished ? BERLIN_RESULT : null}
      />
    );
  },
};

export const YourCall: Story = {
  name: "Needs you (approval slot)",
  args: {
    title: QUOTES_TITLE,
    status: "needs_you",
    steps: quoteSteps(2, "todo"),
    ask: <ApprovalPlaceholder />,
  },
};

export const DecidedAllSent: Story = {
  args: {
    title: QUOTES_TITLE,
    status: "working",
    steps: quoteSteps(3),
    decided: { summary: "10 emails sent. Max will tell you who replies." },
  },
};

export const DecidedSomeNotSent: Story = {
  args: { ...DecidedAllSent.args, decided: { sent: 8, notSent: 2 } },
};

export const DecidedOneFailed: Story = {
  args: { ...DecidedAllSent.args, decided: { sent: 9, failed: 1 } },
};

export const DecidedCantConfirm: Story = {
  args: { ...DecidedAllSent.args, decided: { sent: 9, unconfirmed: 1 } },
};

export const DoneWithNextStep: Story = {
  args: {
    status: "done",
    steps: berlinSteps(4),
    result: BERLIN_RESULT,
    nextStep: {
      ask: "Want me to write a first email to these 20? You approve it before anything is sent.",
      button: "Yes, write it",
    },
  },
};

export const DoneWithoutNextStep: Story = {
  args: { status: "done", steps: berlinSteps(4), result: BERLIN_RESULT },
};

export const Stuck: Story = {
  args: {
    title: "Export last year's invoices",
    expert: TEAMMATES[1],
    teammates: [MAX, TEAMMATES[0]],
    status: "stuck",
    steps: [
      { name: "List what your accountant needs", state: "done" },
      { name: "Open QuickBooks", state: "failed" },
      { name: "Export the invoices", state: "todo" },
      { name: "Save one spreadsheet to Files", state: "todo" },
    ],
    stuckReason:
      "I couldn't open QuickBooks because it isn't connected. I'll pick up from step 2 once it is.",
  },
};

/** "Ask … to try again" is on its way: the button waits, and a second press
 *  asks nothing. */
export const StuckTryingAgain: Story = {
  args: { ...Stuck.args, isRetrying: true },
};

export const StoppedTracking: Story = {
  args: {
    status: "cancelled",
    cancelReason: "untracked",
    steps: berlinSteps(2),
    onTrack: fn(),
  },
};

export const Scheduled: Story = {
  args: {
    title: "Daily digest of new orders",
    status: "scheduled",
    nextRun: "Dec 8, 9:00 AM",
    steps: [
      { name: "Collect yesterday's orders", state: "done" },
      { name: "Send the digest", state: "done" },
    ],
  },
};

export const GivenToSomeoneElse: Story = {
  args: {
    status: "cancelled",
    cancelReason: "reassigned",
    movedTo: { name: "Remy", chatHref: "/copilot?sessionId=remy#task-2" },
    steps: berlinSteps(2),
  },
};

export const Cancelled: Story = {
  args: {
    status: "cancelled",
    cancelReason: "cancelled",
    steps: berlinSteps(2),
  },
};

/** Stands in for the ApprovalQueue card the chat puts in the ask slot. */
function ApprovalPlaceholder() {
  return (
    <div className="flex flex-col gap-3 rounded-xl border border-dashed border-border-strong p-4">
      <Text variant="large" weight="medium">
        OK to send these 10 quote follow-ups?
      </Text>
      <Text variant="body" tone="muted">
        The approval card goes here.
      </Text>
      <div className="flex flex-wrap gap-2">
        <Button size="small">Send all 10</Button>
        <Button size="small" variant="secondary">
          Don&apos;t send any
        </Button>
      </div>
    </div>
  );
}
