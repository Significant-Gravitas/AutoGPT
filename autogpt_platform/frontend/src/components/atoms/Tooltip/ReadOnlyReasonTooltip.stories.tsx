import type { Meta, StoryObj } from "@storybook/nextjs";

import { Button } from "../Button/Button";
import { TooltipProvider } from "./BaseTooltip";
import { ReadOnlyReasonTooltip } from "./ReadOnlyReasonTooltip";

const meta: Meta<typeof ReadOnlyReasonTooltip> = {
  title: "Atoms/ReadOnlyReasonTooltip",
  tags: ["autodocs"],
  component: ReadOnlyReasonTooltip,
  parameters: {
    layout: "centered",
    docs: {
      description: {
        component:
          "Says why a control is off, on hovering or focusing it. Without a reason the control renders as it is, so it can always stand around one.",
      },
    },
  },
  args: {
    reason: "Read-only until Acme's plan is renewed",
  },
};

export default meta;
type Story = StoryObj<typeof meta>;

export const Off: Story = {
  render: function OffControl(args) {
    return (
      <TooltipProvider>
        <ReadOnlyReasonTooltip reason={args.reason}>
          <Button disabled={args.reason !== null}>Run workflow</Button>
        </ReadOnlyReasonTooltip>
      </TooltipProvider>
    );
  },
};

export const On: Story = { ...Off, args: { reason: null } };
