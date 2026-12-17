import { TooltipProvider } from "@/components/atoms/Tooltip/BaseTooltip";
import type { Meta, StoryObj } from "@storybook/nextjs";
import { fn } from "storybook/test";
import { MAX, TEAMMATES } from "../../storyFixtures";
import { TaskPointerCard } from "./TaskPointerCard";

const meta = {
  title: "Copilot/ExpertTaskCard/TaskPointerCard",
  component: TaskPointerCard,
  tags: ["autodocs"],
  parameters: {
    layout: "fullscreen",
    docs: {
      description: {
        component:
          "In Otto's chat when Otto handed the work to an Expert: the task, who has it, where it stands, and the way to that Expert's chat. Otto never speaks here in the Expert's voice.",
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
    title: "Follow up with yesterday's quote requests",
    expert: MAX,
    teammates: TEAMMATES,
    chatHref: "/copilot?sessionId=max-chat",
    onReassign: fn(),
    onStopTracking: fn(),
  },
} satisfies Meta<typeof TaskPointerCard>;
export default meta;

type Story = StoryObj<typeof meta>;

export const Working: Story = {
  args: {
    status: "working",
    currentLine: "Reading the 8 requests",
    isLive: true,
  },
};

export const NeedsYou: Story = {
  args: {
    status: "needs_you",
    currentLine: "The drafts are ready for your OK",
  },
};

export const Done: Story = {
  args: { status: "done", currentLine: "8 follow-ups sent" },
};

export const Stuck: Story = {
  args: {
    status: "stuck",
    stuckReason: "Gmail is not connected, so the drafts can't be saved.",
  },
};

export const StoppedTracking: Story = {
  args: { status: "cancelled", cancelReason: "untracked", onTrack: fn() },
};

export const TrackingAgain: Story = {
  args: {
    status: "cancelled",
    cancelReason: "untracked",
    onTrack: fn(),
    isTracking: true,
  },
};

export const LongTitle: Story = {
  args: {
    title:
      "Follow up with every studio in Berlin, Hamburg and Munich that asked for a framing quote in the last three months",
    status: "working",
    currentLine:
      "Reading 48 quote requests and checking which ones already got a reply",
  },
};
