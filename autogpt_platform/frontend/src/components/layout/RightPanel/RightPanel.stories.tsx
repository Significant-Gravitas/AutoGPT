import type { Meta, StoryObj } from "@storybook/nextjs";
import { useState } from "react";
import { Button } from "@/components/atoms/Button/Button";
import { Text } from "@/components/atoms/Text/Text";
import { cn } from "@/lib/utils";
import { RightPanel } from "./RightPanel";

const meta = {
  title: "Layout/RightPanel",
  component: RightPanel,
  parameters: {
    layout: "fullscreen",
  },
  tags: ["autodocs"],
} satisfies Meta<typeof RightPanel>;

export default meta;
type Story = StoryObj<typeof meta>;

interface DemoProps {
  variant: "flat" | "card";
  side?: "left" | "right";
}

function RightPanelDemo({ variant, side = "right" }: DemoProps) {
  const [open, setOpen] = useState(true);
  const [width, setWidth] = useState(420);

  return (
    <div
      className={cn(
        "flex h-screen bg-surface",
        side === "left" && "flex-row-reverse",
      )}
    >
      <div className="flex min-w-0 flex-1 flex-col items-center justify-center gap-4">
        <Text variant="body" tone="secondary">
          The main column. Drag the panel&apos;s inner edge to resize it.
        </Text>
        <Button variant="outline" size="small" onClick={() => setOpen(!open)}>
          {open ? "Close panel" : "Open panel"}
        </Button>
      </div>
      <RightPanel
        variant={variant}
        side={side}
        open={open}
        width={width}
        onWidthChange={setWidth}
        minWidth={280}
        maxWidth={640}
        reservedWidth={320}
      >
        <div className="flex flex-col gap-2 p-6">
          <Text variant="large" weight="semibold" as="h2" tone="primary">
            Files
          </Text>
          <Text variant="body" tone="secondary">
            The caller owns everything in here: the header, the tabs and the
            content.
          </Text>
        </div>
      </RightPanel>
    </div>
  );
}

export const Flat: Story = {
  args: {
    open: true,
    width: 420,
    minWidth: 280,
    onWidthChange: () => {},
    children: null,
  },
  render: () => <RightPanelDemo variant="flat" />,
};

export const Card: Story = {
  args: {
    open: true,
    width: 420,
    minWidth: 280,
    onWidthChange: () => {},
    children: null,
  },
  render: () => <RightPanelDemo variant="card" />,
};

export const Left: Story = {
  args: {
    open: true,
    width: 420,
    minWidth: 280,
    onWidthChange: () => {},
    children: null,
  },
  render: () => <RightPanelDemo variant="flat" side="left" />,
};
