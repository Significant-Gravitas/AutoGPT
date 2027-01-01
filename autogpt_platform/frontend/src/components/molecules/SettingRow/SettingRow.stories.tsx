import type { Meta, StoryObj } from "@storybook/nextjs";
import { useState } from "react";
import { SettingRow } from "./SettingRow";

const meta: Meta<typeof SettingRow> = {
  title: "Molecules/SettingRow",
  component: SettingRow,
  tags: ["autodocs"],
  parameters: {
    docs: {
      description: {
        component:
          "One on/off setting: its name, a line that says what it does, and the switch.",
      },
    },
  },
  args: {
    label: "Sound",
    description: "Play a chime with each one.",
    checked: true,
    onCheckedChange: () => {},
  },
};

export default meta;
type Story = StoryObj<typeof meta>;

export const Basic: Story = {
  render: function BasicStory(args) {
    const [checked, setChecked] = useState(args.checked);
    return (
      <SettingRow
        {...args}
        checked={checked}
        onCheckedChange={() => setChecked(!checked)}
      />
    );
  },
};

export const Disabled: Story = {
  args: { checked: false, disabled: true },
};

export const ReadOnly: Story = {
  args: { readOnly: true },
};
