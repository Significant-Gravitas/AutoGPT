import type { Meta, StoryObj } from "@storybook/nextjs";
import { useState } from "react";
import { Button } from "@/components/atoms/Button/Button";
import { TeamTile } from "@/components/atoms/TeamTile/TeamTile";
import { TeamRow } from "../TeamRow/TeamRow";
import {
  MultiSelector,
  MultiSelectorContent,
  MultiSelectorInput,
  MultiSelectorItem,
  MultiSelectorList,
  MultiSelectorTrigger,
} from "./MultiSelect";

const meta: Meta<typeof MultiSelector> = {
  title: "Molecules/MultiSelect",
  component: MultiSelector,
  parameters: { layout: "centered" },
};

export default meta;
type Story = StoryObj<typeof MultiSelector>;

const FRUIT = ["Apples", "Bananas", "Cherries", "Dates", "Elderberries"];

interface Props {
  initial: string[];
  disabled?: string;
}

function Picker({ initial, disabled }: Props) {
  const [values, setValues] = useState(initial);
  return (
    <div className="w-[360px]">
      <MultiSelector values={values} onValuesChange={setValues}>
        <MultiSelectorTrigger>
          <MultiSelectorInput aria-label="Fruit" placeholder="Pick fruit" />
        </MultiSelectorTrigger>
        <MultiSelectorContent>
          <MultiSelectorList>
            {FRUIT.map((option) => (
              <MultiSelectorItem
                key={option}
                value={option}
                disabled={option === disabled}
              >
                {option}
              </MultiSelectorItem>
            ))}
          </MultiSelectorList>
        </MultiSelectorContent>
      </MultiSelector>
    </div>
  );
}

export const Empty: Story = { render: () => <Picker initial={[]} /> };
export const WithValues: Story = {
  render: () => <Picker initial={["Apples", "Cherries"]} />,
};
export const WithDisabledOption: Story = {
  render: () => <Picker initial={["Apples"]} disabled="Dates" />,
};

const TEAM_NAMES =
  "Brand,Customer onboarding and renewals,Data,Design,Events,Finance,Growth,Legal,Partners,Platform,Research,Sales,Support".split(
    ",",
  );
const TEAMS = TEAM_NAMES.map((name, index) => ({
  id: `team-${index}`,
  name,
  memberCount: index + 2,
  isDefault: false,
  joinPolicy: "OPEN" as const,
}));

function TeamField({ initial }: { initial: string[] }) {
  const [values, setValues] = useState(initial);
  const byID = new Map(TEAMS.map((team) => [team.id, team]));
  return (
    <div className="flex w-[320px] flex-col gap-3">
      <MultiSelector
        variant="field"
        values={values}
        onValuesChange={setValues}
        describeValue={(id) => {
          const name = byID.get(id)?.name ?? "";
          return {
            label: name,
            content: (
              <>
                <TeamTile
                  teamId={id}
                  name={name}
                  isDefault={false}
                  size="row"
                />
                <bdi className="truncate">{name}</bdi>
              </>
            ),
          };
        }}
      >
        <MultiSelectorTrigger>
          <MultiSelectorInput
            aria-label="Hire for"
            placeholder="Search your teams"
          />
        </MultiSelectorTrigger>
        <MultiSelectorContent>
          <MultiSelectorList
            emptyText={(typed) => `No team of yours matches “${typed}”.`}
          >
            {TEAMS.map((team) => (
              <MultiSelectorItem
                key={team.id}
                value={team.id}
                searchText={team.name}
                disabled={team.name === "Support"}
              >
                <TeamRow
                  team={team}
                  detail={
                    team.name === "Support"
                      ? "Lee manages Support's experts."
                      : `${team.memberCount} members`
                  }
                />
              </MultiSelectorItem>
            ))}
          </MultiSelectorList>
        </MultiSelectorContent>
      </MultiSelector>
      <Button>Hire for {values.length} teams</Button>
    </div>
  );
}

/** In the page's flow: the list pushes what is under it down. */
export const Field: Story = {
  render: () => <TeamField initial={["team-3", "team-9"]} />,
};
export const FieldWithManyChosen: Story = {
  render: () => <TeamField initial={TEAMS.slice(2, 11).map(({ id }) => id)} />,
};
