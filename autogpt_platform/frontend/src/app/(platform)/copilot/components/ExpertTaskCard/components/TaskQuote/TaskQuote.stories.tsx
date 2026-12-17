import { Text } from "@/components/atoms/Text/Text";
import type { Meta, StoryObj } from "@storybook/nextjs";
import { fn } from "storybook/test";
import { TaskQuote } from "./TaskQuote";

const meta = {
  title: "Copilot/ExpertTaskCard/TaskQuote",
  component: TaskQuote,
  tags: ["autodocs"],
  parameters: {
    layout: "fullscreen",
    docs: {
      description: {
        component:
          "The small quote above an Expert's update when the customer has moved on: the message where the task started, or the task's title when no message started it. Picking it jumps there.",
      },
    },
  },
  decorators: [
    (Story) => (
      <div className="mx-auto flex w-full max-w-xl flex-col gap-2">
        <Story />
        <Text variant="body-md">
          All 10 are sent. I&apos;ll tell you here when someone replies.
        </Text>
      </div>
    ),
  ],
  args: {
    title: "Follow up on 10 open quotes",
    onJump: fn(),
  },
} satisfies Meta<typeof TaskQuote>;
export default meta;

type Story = StoryObj<typeof meta>;

export const CustomerMessage: Story = {
  args: { startText: "Can you follow up on the quotes nobody answered?" },
};

export const TitleFallback: Story = {
  name: "Title (no customer message)",
  args: { startText: null },
};

export const LongMessage: Story = {
  args: {
    startText:
      "Can you follow up on the quotes nobody answered? Start with the galleries, then the photographers, and skip anyone who already said no last month. Keep it short and friendly, and mention the price holds until Friday.",
  },
};
