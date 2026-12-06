import { TooltipProvider } from "@/components/atoms/Tooltip/BaseTooltip";
import type { Meta, StoryObj } from "@storybook/nextjs";
import { fn } from "storybook/test";
import { ExpertTaskCard } from "./ExpertTaskCard";
import { ExpertTaskCardError } from "./components/ExpertTaskCardError/ExpertTaskCardError";
import { ExpertTaskCardSkeleton } from "./components/ExpertTaskCardSkeleton/ExpertTaskCardSkeleton";
import {
  BERLIN_TITLE,
  LONG_STEPS,
  MAX,
  TEAMMATES,
  berlinSteps,
} from "./storyFixtures";

const meta = {
  title: "Copilot/ExpertTaskCard/States",
  component: ExpertTaskCard,
  parameters: {
    layout: "fullscreen",
    docs: {
      description: {
        component:
          "Loading, error and empty states of the task card, and the edge cases: a very long to-do list and long titles and names.",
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
  },
} satisfies Meta<typeof ExpertTaskCard>;
export default meta;

type Story = StoryObj<typeof meta>;

export const Loading: Story = {
  args: { status: "working", steps: [] },
  render: () => <ExpertTaskCardSkeleton />,
};

export const LoadError: Story = {
  name: "Error",
  args: { status: "working", steps: [] },
  render: () => (
    <ExpertTaskCardError
      status={500}
      message="The task could not be loaded."
      onRetry={fn()}
    />
  ),
};

export const NoSteps: Story = {
  args: {
    status: "working",
    steps: [],
    currentLine: "Reading your message",
  },
};

export const ThreeHundredSteps: Story = {
  name: "300 steps",
  args: {
    title: "Check the websites of 300 design agencies",
    status: "working",
    steps: LONG_STEPS,
    defaultStepsOpen: true,
    currentLine: "Checking the website of agency 138 of 300",
  },
};

export const LongTitleAndNames: Story = {
  args: {
    title:
      "Follow up with every architecture and interior design studio in Berlin, Hamburg and Munich that asked for a framing quote in the last three months",
    expert: {
      ...MAX,
      name: "Maximiliane-Alexandra",
      role: "Senior Sales Development Representative for Northern Europe",
    },
    status: "needs_you",
    steps: berlinSteps(2),
    currentLine:
      "Waiting for your OK on the follow-up emails to 48 studios before anything is sent",
  },
};

export const OttoOwnsIt: Story = {
  args: {
    title: "Tidy up the shared drive",
    expert: null,
    status: "working",
    steps: berlinSteps(1),
    currentLine: "Sorting 140 files into folders",
  },
};
