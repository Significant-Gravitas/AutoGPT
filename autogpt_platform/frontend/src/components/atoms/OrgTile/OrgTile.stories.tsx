import type { Meta, StoryObj } from "@storybook/nextjs";

import { OrgTile } from "./OrgTile";

const meta: Meta<typeof OrgTile> = {
  title: "Atoms/OrgTile",
  component: OrgTile,
  args: { name: "Acme" },
  argTypes: {
    size: {
      control: "inline-radio",
      options: ["small", "medium", "large", "xlarge"],
    },
  },
};

export default meta;
type Story = StoryObj<typeof OrgTile>;

export const Small: Story = {};

export const Sizes: Story = {
  render: (args) => (
    <div className="flex items-center gap-3">
      <OrgTile {...args} size="small" />
      <OrgTile {...args} size="medium" />
      <OrgTile {...args} size="large" />
      <OrgTile {...args} size="xlarge" />
    </div>
  ),
};

export const TwoLetters: Story = {
  render: (args) => (
    <div className="flex items-center gap-3">
      <OrgTile {...args} letters="AC" size="small" />
      <OrgTile {...args} letters="AC" size="medium" />
      <OrgTile {...args} letters="AC" size="large" />
    </div>
  ),
};
