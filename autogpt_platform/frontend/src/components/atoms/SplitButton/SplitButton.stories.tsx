import { Icon } from "@/components/atoms/Icon/Icon";
import { PlusSignIcon } from "@hugeicons/core-free-icons";
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuTrigger,
} from "@/components/molecules/DropdownMenu/DropdownMenu";
import type { Meta, StoryObj } from "@storybook/nextjs";
import type { ComponentProps } from "react";
import { SplitButton } from "./SplitButton";

const meta: Meta<typeof SplitButton> = {
  title: "Atoms/SplitButton",
  component: SplitButton,
  tags: ["autodocs"],
  parameters: {
    layout: "centered",
    docs: {
      description: {
        component:
          "A primary action button joined to a caret that opens a menu of alternate actions. It is handed the menu, a DropdownMenu or a TeamMenu, and gives it the caret to open it with.",
      },
    },
  },
  argTypes: {
    variant: {
      control: "select",
      options: ["primary", "secondary", "ghost", "outline", "destructive"],
      description: "Button variant applied to both segments.",
    },
    size: {
      control: "select",
      options: ["small", "large"],
      description: "Button size applied to both segments.",
    },
    loading: {
      control: "boolean",
      description: "Show a spinner on the primary segment.",
    },
    disabled: { control: "boolean", description: "Disable both segments." },
    primaryLabel: {
      control: "text",
      description: "Label for the primary action.",
    },
  },
};

export default meta;
type Story = StoryObj<typeof meta>;

const sampleMenu: ComponentProps<typeof SplitButton>["menu"] = (caret) => (
  <DropdownMenu>
    <DropdownMenuTrigger asChild>{caret({})}</DropdownMenuTrigger>
    <DropdownMenuContent align="end">
      <DropdownMenuItem>Acme</DropdownMenuItem>
      <DropdownMenuItem>Design</DropdownMenuItem>
      <DropdownMenuItem>Growth</DropdownMenuItem>
    </DropdownMenuContent>
  </DropdownMenu>
);

export const Basic: Story = {
  args: {
    primaryLabel: "Add to Acme",
    variant: "primary",
    size: "large",
    menu: sampleMenu,
  },
  render: function BasicStory(args) {
    return <SplitButton {...args} onPrimaryClick={() => {}} />;
  },
};

export const Ghost: Story = {
  args: {
    primaryLabel: "Add to Design",
    variant: "ghost",
    size: "small",
    leftIcon: <Icon icon={PlusSignIcon} size={14} />,
    menu: sampleMenu,
  },
  render: function GhostStory(args) {
    return <SplitButton {...args} onPrimaryClick={() => {}} />;
  },
};

export const Loading: Story = {
  args: {
    primaryLabel: "Adding...",
    variant: "primary",
    size: "large",
    loading: true,
    menu: sampleMenu,
  },
  render: function LoadingStory(args) {
    return <SplitButton {...args} onPrimaryClick={() => {}} />;
  },
};

export const Disabled: Story = {
  args: {
    primaryLabel: "Add to Acme",
    variant: "secondary",
    size: "large",
    disabled: true,
    menu: sampleMenu,
  },
  render: function DisabledStory(args) {
    return <SplitButton {...args} onPrimaryClick={() => {}} />;
  },
};
