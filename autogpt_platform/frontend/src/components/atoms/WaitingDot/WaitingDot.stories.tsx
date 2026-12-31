import type { Meta, StoryObj } from "@storybook/nextjs";

import { WaitingDot } from "./WaitingDot";

const meta: Meta<typeof WaitingDot> = {
  title: "Atoms/WaitingDot",
  component: WaitingDot,
  args: { on: "canvas", className: "-top-1 -right-1" },
  argTypes: {
    on: { control: "inline-radio", options: ["canvas", "shell", "surface"] },
  },
};

export default meta;
type Story = StoryObj<typeof WaitingDot>;

export const OnACorner: Story = {
  render: (args) => (
    <span className="relative inline-flex rounded-lg bg-surface-muted p-4">
      <WaitingDot {...args} />
    </span>
  ),
};
