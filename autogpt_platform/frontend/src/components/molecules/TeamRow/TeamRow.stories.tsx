import type { Meta, StoryObj } from "@storybook/nextjs";
import { useState } from "react";

import { formatTeamSize, type RowTeam } from "./helpers";
import { TeamChoice } from "./TeamChoice";
import { TeamRow } from "./TeamRow";

const TEAMS: RowTeam[] = [
  team("general", "General", 12, { isDefault: true }),
  team("design", "Design", 5),
  team("finance", "Finance", 3, { joinPolicy: "PRIVATE" }),
  team("renewals", "Customer onboarding and renewals, Europe", 1),
];

function team(
  id: string,
  name: string,
  memberCount: number,
  more: Partial<RowTeam> = {},
): RowTeam {
  return {
    id,
    name,
    memberCount,
    isDefault: false,
    joinPolicy: "OPEN",
    ...more,
  };
}

const meta: Meta<typeof TeamRow> = {
  title: "Molecules/TeamRow",
  component: TeamRow,
  args: { team: TEAMS[1], detail: formatTeamSize(TEAMS[1], "Acme") },
};

export default meta;
type Story = StoryObj<typeof TeamRow>;

export const Basic: Story = {};

export const Teams: Story = {
  render: () => (
    <ul className="flex w-80 flex-col gap-3">
      {TEAMS.map((item) => (
        <li key={item.id}>
          <TeamRow team={item} detail={formatTeamSize(item, "Acme")} />
        </li>
      ))}
    </ul>
  ),
};

function Choices({ isDrawer }: { isDrawer: boolean }) {
  const [picked, setPicked] = useState("design");
  return (
    <div role="radiogroup" aria-label="Which team?" className="w-80">
      {TEAMS.map((item) => {
        const isDisabled = item.id === "finance";
        const size = formatTeamSize(item, "Acme");
        return (
          <TeamChoice
            key={item.id}
            isSelected={picked === item.id}
            isDisabled={isDisabled}
            isDrawer={isDrawer}
            onSelect={() => setPicked(item.id)}
          >
            <TeamRow
              team={item}
              detail={
                isDisabled
                  ? `${size} · Elena Petrova manages Finance's experts.`
                  : size
              }
            />
          </TeamChoice>
        );
      })}
    </div>
  );
}

export const ChoicesInAMenu: Story = {
  render: () => <Choices isDrawer={false} />,
};

export const ChoicesInADrawer: Story = { render: () => <Choices isDrawer /> };
