import type { Meta, StoryObj } from "@storybook/nextjs";

import { RoutineNotice } from "./RoutineNotice";

const START =
  "It runs on your usage in Acme, and everyone in the team who can work with Maria can read its runs. It reads and writes its result, and sends or changes nothing.";

const meta: Meta<typeof RoutineNotice> = {
  title: "Molecules/RoutineNotice",
  component: RoutineNotice,
  decorators: [
    (Story) => (
      <div className="w-96 max-w-full">
        <Story />
      </div>
    ),
  ],
  args: { notice: `${START} It may use no connected account.` },
};

export default meta;
type Story = StoryObj<typeof RoutineNotice>;

export const Basic: Story = {};

/** Every sentence the server can write, with names that have points of their own. */
export const WithAccountsAndAddresses: Story = {
  args: {
    notice: `${START} It may use Design wiki (notion), reports@acme.com (google). Before it uses these accounts it may search the web and open pages. After that it can ask each account anything, also with what it read in the others. An account that searches or looks things up on the web, opens pages or asks a model is closed from then on, like the web itself. Its instructions let it open acme.com, docs.acme.com.`,
  },
};
