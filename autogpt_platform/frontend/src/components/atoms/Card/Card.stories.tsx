import type { Meta, StoryObj } from "@storybook/nextjs";

import { Button } from "@/components/atoms/Button/Button";
import { Text } from "@/components/atoms/Text/Text";

import { Card } from "./Card";

const meta: Meta<typeof Card> = {
  title: "Atoms/Card",
  component: Card,
  tags: ["autodocs"],
  parameters: {
    layout: "centered",
    docs: {
      description: {
        component:
          "A surface that holds one thing. `size` is for a card that is the whole page: `roomy` has 32px inside, `page` the same on a computer and 24px on a phone.",
      },
    },
  },
  args: {
    className: "w-80",
    children: <Text variant="body">Everything about one thing.</Text>,
  },
};

export default meta;
type Story = StoryObj<typeof meta>;

export const Default: Story = {};

/** Brings no padding: what is inside sets its own. */
export const Outlined: Story = {
  args: {
    variant: "outlined",
    children: (
      <div className="p-4">
        <Text variant="body">Everything about one thing.</Text>
      </div>
    ),
  },
};

/** Brings no padding, so that rows can run to its edges. */
export const Panel: Story = {
  args: {
    variant: "panel",
    children: (
      <div className="divide-y divide-separator">
        <Text variant="body" className="block px-4 py-3">
          One way to get help
        </Text>
        <Text variant="body" className="block px-4 py-3">
          Another way to get help
        </Text>
      </div>
    ),
  },
};

export const Roomy: Story = { args: { size: "roomy" } };

/** Narrow the window to see it tighten. */
export const Page: Story = {
  args: {
    size: "page",
    className: "w-full max-w-[30rem]",
    children: (
      <div className="flex flex-col gap-5">
        <Text variant="h3" as="h1">
          Join Acme?
        </Text>
        <Text variant="body" tone="secondary">
          You&apos;ll work there with Otto and the workflows Acme has built.
        </Text>
        <div>
          <Button>Join Acme</Button>
        </div>
      </div>
    ),
  },
};
