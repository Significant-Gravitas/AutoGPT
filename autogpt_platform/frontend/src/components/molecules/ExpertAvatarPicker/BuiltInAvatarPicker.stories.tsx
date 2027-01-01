import type { Meta, StoryObj } from "@storybook/nextjs";
import { fn, userEvent, within } from "storybook/test";
import { DEFAULT_EXPERT_AVATAR_URL } from "../ExpertAvatar/helpers";
import { BuiltInAvatarPicker } from "./BuiltInAvatarPicker";

const meta = {
  title: "Molecules/BuiltInAvatarPicker",
  component: BuiltInAvatarPicker,
  args: {
    name: "Maria",
    categories: ["marketing"],
    avatarUrl: DEFAULT_EXPERT_AVATAR_URL,
    note: "A team's expert uses one of our pictures, so everyone in Design sees the same face.",
    isSaving: false,
    onPick: fn(),
  },
  decorators: [
    (Story) => (
      <div className="w-full max-w-lg">
        <Story />
      </div>
    ),
  ],
} satisfies Meta<typeof BuiltInAvatarPicker>;

export default meta;
type Story = StoryObj<typeof meta>;

export const Basic: Story = {};

/** Only a picture other than the expert's own can be used. */
export const AnotherPicture: Story = {
  play: async ({ canvasElement }) => {
    await userEvent.click(
      within(canvasElement).getByRole("button", { name: "Another picture" }),
    );
  },
};

export const Saving: Story = { args: { isSaving: true } };
