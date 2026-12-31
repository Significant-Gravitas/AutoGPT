import type { Meta, StoryObj } from "@storybook/nextjs";

import { WaitingDot } from "./WaitingDot";

const meta: Meta<typeof WaitingDot> = {
  title: "Atoms/WaitingDot",
  component: WaitingDot,
};

export default meta;
type Story = StoryObj<typeof WaitingDot>;

export const OnACorner: Story = {
  render: () => (
    <span className="relative inline-flex rounded-lg bg-surface-muted p-4">
      <WaitingDot className="-top-1 -right-1 ring-canvas" />
    </span>
  ),
};
