import type { Meta, StoryObj } from "@storybook/nextjs";
import { useState } from "react";

import { Button } from "@/components/atoms/Button/Button";
import { formatTeamSize, type RowTeam } from "./helpers";
import { TeamChoice } from "./TeamChoice";
import { type Choice, TeamChoiceList } from "./TeamChoiceList";
import { TeamChoiceMenu } from "./TeamChoiceMenu";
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

function toChoice(item: RowTeam): Choice {
  return {
    id: item.id,
    name: item.name,
    row: <TeamRow team={item} detail={formatTeamSize(item, "Acme")} />,
    isDisabled: item.id === "finance",
  };
}

const MANY = [
  ...TEAMS,
  ...["Growth", "Legal", "Platform", "Support"].map((name) =>
    team(name.toLowerCase(), name, 4),
  ),
];

function SearchableList() {
  const [picked, setPicked] = useState("design");
  return (
    <div className="w-full max-w-96">
      <TeamChoiceList
        label="Which team?"
        choices={MANY.map(toChoice)}
        selectedID={picked}
        isDrawer={false}
        note="Only teams you are in."
        onSelect={setPicked}
      />
    </div>
  );
}

/** With more than seven teams there is a search. */
export const ListWithSearch: Story = { render: () => <SearchableList /> };

function Menu() {
  const [picked, setPicked] = useState("design");
  return (
    <TeamChoiceMenu
      label="Which team?"
      choices={TEAMS.map(toChoice)}
      selectedID={picked}
      trigger={
        <Button variant="secondary" size="small">
          {TEAMS.find(({ id }) => id === picked)?.name}
        </Button>
      }
      onSelect={setPicked}
    />
  );
}

/** The list behind a button: a menu here, a drawer in a narrow window. */
export const MenuBehindAButton: Story = { render: () => <Menu /> };
