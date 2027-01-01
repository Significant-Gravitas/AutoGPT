import type { Meta, StoryObj } from "@storybook/nextjs";
import { useState } from "react";

import { DateTimeInput, type DateTimeInputProps } from "./DateTimeInput";

const meta: Meta<typeof DateTimeInput> = {
  title: "Atoms/DateTimeInput",
  component: DateTimeInput,
  decorators: [
    (Story) => (
      <div className="w-96 max-w-full">
        <Story />
      </div>
    ),
  ],
  args: { id: "new-time", label: "New time" },
  render: (args) => <Controlled {...args} />,
};

export default meta;
type Story = StoryObj<typeof DateTimeInput>;

function Controlled({ value, ...props }: DateTimeInputProps) {
  const [picked, setPicked] = useState(value);
  return <DateTimeInput {...props} value={picked} onChange={setPicked} />;
}

export const Empty: Story = {};

/** The calendar opens on the month of the value, not on this month. */
export const InAnotherMonth: Story = {
  args: { value: "2027-01-01T06:00" },
};

export const WithError: Story = {
  args: {
    value: "2026-12-31T06:00",
    error: "That time has already passed. Give a future one.",
  },
};
