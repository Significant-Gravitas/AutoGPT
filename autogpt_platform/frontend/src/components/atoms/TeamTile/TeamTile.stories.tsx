import type { Meta, StoryObj } from "@storybook/nextjs";

import { TeamTile } from "./TeamTile";

const meta: Meta<typeof TeamTile> = {
  title: "Atoms/TeamTile",
  component: TeamTile,
  args: { teamId: "team-design", name: "Design", isDefault: false },
  argTypes: {
    size: { control: "inline-radio", options: ["row", "small", "large"] },
  },
};

export default meta;
type Story = StoryObj<typeof TeamTile>;

export const Small: Story = {};

export const Sizes: Story = {
  render: (args) => (
    <div className="flex items-center gap-3">
      <TeamTile {...args} size="row" />
      <TeamTile {...args} size="small" />
      <TeamTile {...args} size="large" />
    </div>
  ),
};

export const Teams: Story = {
  render: () => (
    <div className="flex items-center gap-3">
      <TeamTile teamId="general" name="General" isDefault />
      {["Design", "Engineering", "Marketing", "Ops", "Sales"].map((name) => (
        <TeamTile
          key={name}
          teamId={`team-${name}`}
          name={name}
          isDefault={false}
        />
      ))}
    </div>
  ),
};
