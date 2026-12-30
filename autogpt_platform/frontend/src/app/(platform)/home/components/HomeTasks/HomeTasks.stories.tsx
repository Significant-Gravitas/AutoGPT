import type { Meta, StoryObj } from "@storybook/nextjs";
import { useState, type ComponentProps } from "react";
import { fn } from "storybook/test";
import {
  answeredElsewhere,
  emptyHome,
  fiftyCards,
  longTask,
  longWords,
  newResults,
  noSteps,
  scheduledOnly,
} from "./__fixtures__/edges";
import {
  busyDay,
  firstVisit,
  IDEAS,
  lotsWaiting,
  nextMorning,
  quietDay,
} from "./__fixtures__/moments";
import { allSections } from "./__fixtures__/sections";
import { HomeTasks } from "./HomeTasks";

const meta: Meta<typeof HomeTasks> = {
  title: "Home/HomeTasks",
  component: HomeTasks,
  tags: ["autodocs"],
  parameters: {
    layout: "fullscreen",
    docs: {
      description: {
        component:
          "Home under the message box with the tasks flag on: a heading that sums up the page, then Needs you (one decision at a time), Ready for you, In motion and Every week, each left out when empty, then the team row and finished work. Presentational: the data layer maps the Home feed onto `view` and wires the callbacks. Each story is a moment as data.",
      },
    },
  },
  decorators: [
    // The preview pads every story by 2rem; Home sits edge to edge under the
    // message box, so the widths here match the app's.
    (Story) => (
      <div className="-m-8 min-h-screen bg-surface">
        <Story />
      </div>
    ),
  ],
  args: {
    status: "ready",
    onAnswerApprovals: fn(),
    onAnswerQuestion: fn(),
    onCardAction: fn(),
    onNextStep: fn(),
    onOpenFile: fn(),
    onSkip: fn(),
    onOpenInChat: fn(),
    onStartIdea: fn(),
    onAnotherIdea: fn(),
    onOpenExpert: fn(),
    onMessageExpert: fn(),
    onOpenFinished: fn(),
    onOpenFinishedTask: fn(),
    onAcceptStarter: fn(),
    onRetry: fn(),
  },
};

export default meta;
type Story = StoryObj<typeof meta>;

export const FirstVisit: Story = { args: { view: firstVisit } };

export const AllSections: Story = {
  name: "Every section (the mock's Home)",
  args: { view: allSections },
};

export const NextMorning: Story = {
  name: "Next morning (one approval)",
  args: { view: nextMorning },
};

export const BusyDay: Story = {
  name: "Busy day (stuck on a sign-in)",
  args: { view: busyDay },
};

function QuietDayDemo(props: ComponentProps<typeof HomeTasks>) {
  const [index, setIndex] = useState(0);
  return (
    <HomeTasks
      {...props}
      view={props.view && { ...props.view, idea: IDEAS[index % IDEAS.length] }}
      onAnotherIdea={() => {
        props.onAnotherIdea();
        setIndex((value) => value + 1);
      }}
    />
  );
}

export const QuietDay: Story = {
  args: { view: quietDay },
  render: (args) => <QuietDayDemo {...args} />,
};

export const LotsWaiting: Story = {
  name: "Lots waiting (14 approvals in 5 cards)",
  args: { view: lotsWaiting },
};

export const NewResults: Story = { args: { view: newResults } };

export const AnsweredElsewhere: Story = { args: { view: answeredElsewhere } };

export const Loading: Story = { args: { view: null, status: "loading" } };

export const LoadFailed: Story = { args: { view: null, status: "error" } };

export const Empty: Story = {
  name: "Empty (nothing at all)",
  args: { view: emptyHome },
};

export const ScheduledOnly: Story = { args: { view: scheduledOnly } };

export const LongTask: Story = {
  name: "A 300-step task that stopped",
  args: { view: longTask },
};

export const NoSteps: Story = {
  name: "A task with no steps",
  args: { view: noSteps },
};

export const FiftyCards: Story = {
  name: "50 cards waiting",
  args: { view: fiftyCards },
};

export const LongWords: Story = {
  name: "Very long titles and names",
  args: { view: longWords },
};
