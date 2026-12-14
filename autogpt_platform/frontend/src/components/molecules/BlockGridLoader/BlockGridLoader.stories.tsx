import type { Meta, StoryObj } from "@storybook/nextjs";
import { BlockGridLoader } from "./BlockGridLoader";

const meta: Meta<typeof BlockGridLoader> = {
  title: "Molecules/BlockGridLoader",
  component: BlockGridLoader,
  tags: ["autodocs"],
  parameters: {
    layout: "centered",
    docs: {
      description: {
        component:
          "A grid of slabs that rise and fall in a wave, with a title and a line of status under it that steps through what is happening and rests on the last step. For a wait of a few seconds that fills a page or a dialog. Under prefers-reduced-motion the grid stands still and the status cross-fades.",
      },
    },
  },
  argTypes: {
    title: { control: "text", description: "What is being waited for." },
    steps: {
      control: "object",
      description: "Status lines, shown one at a time.",
    },
  },
};

export default meta;
type Story = StoryObj<typeof meta>;

export const Basic: Story = {
  args: {
    title: "Getting Maria ready",
    steps: [
      "Reading the role and notes you gave them",
      "Setting up their workspace",
      "Writing their first message to you",
    ],
  },
};

export const TitleOnly: Story = {
  args: { title: "Creating Maria" },
};
