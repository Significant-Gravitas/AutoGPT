"use client";

import { useState } from "react";

import { Button } from "@/components/atoms/Button/Button";
import { Text } from "@/components/atoms/Text/Text";
import {
  TabsLine,
  TabsLineContent,
  TabsLineList,
  TabsLineTrigger,
} from "@/components/molecules/TabsLine/TabsLine";
import { formatTeamSize } from "@/components/molecules/TeamRow/helpers";
import { TeamChoice } from "@/components/molecules/TeamRow/TeamChoice";
import { TeamRow } from "@/components/molecules/TeamRow/TeamRow";
import type { Team } from "@/services/org-team/store";

import { GrantCapability } from "../../../helpers";
import type { Terms } from "../useShareActions";
import { ChoiceGroup } from "./ChoiceGroup";

const LONGEST_NAME_ON_BUTTON = 24;

interface Props {
  team: Team;
  organizationName: string;
  isSharing: boolean;
  hasFailed: boolean;
  onChangeTeam: () => void;
  onShare: (terms: Terms) => void;
}

/** What a team will get, checked before it gets it. */
export function PickedTeam({
  team,
  organizationName,
  isSharing,
  hasFailed,
  onChangeTeam,
  onShare,
}: Props) {
  const [capability, setCapability] = useState<string>(GrantCapability.Execute);
  const [getsEveryChange, setGetsEveryChange] = useState(false);

  return (
    <fieldset
      disabled={isSharing}
      aria-label={team.name}
      className="flex min-w-0 flex-col gap-4 rounded-2xl border border-border-base bg-surface p-4"
      data-testid="share-picked-team"
    >
      <div className="flex items-center gap-3">
        <TeamRow team={team} detail={formatTeamSize(team, organizationName)} />
        <Button
          variant="ghost"
          size="row"
          tone="secondary"
          onClick={onChangeTeam}
          className="shrink-0"
        >
          Change team
        </Button>
      </div>

      <TabsLine variant="pill" value={capability} onValueChange={setCapability}>
        <TabsLineList
          aria-label={`What ${team.name} can do`}
          className="w-auto"
        >
          <TabsLineTrigger value={GrantCapability.View}>
            Can view
          </TabsLineTrigger>
          <TabsLineTrigger value={GrantCapability.Execute}>
            Can run
          </TabsLineTrigger>
        </TabsLineList>
        <TabsLineContent value={GrantCapability.View}>
          <Text variant="small" tone="muted">
            They look inside. They can&apos;t run it or change it.
          </Text>
        </TabsLineContent>
        <TabsLineContent value={GrantCapability.Execute}>
          <Text variant="small" tone="muted">
            They run it and look inside. They can&apos;t change it.
          </Text>
        </TabsLineContent>
      </TabsLine>

      <div className="flex flex-col gap-1.5">
        <Text
          variant="small"
          weight="medium"
          tone="secondary"
          id="share-when-it-changes"
        >
          When this workflow changes
        </Text>
        <ChoiceGroup aria-labelledby="share-when-it-changes">
          <TeamChoice
            isSelected={!getsEveryChange}
            tabIndex={getsEveryChange ? -1 : 0}
            isDrawer={false}
            onSelect={() => setGetsEveryChange(false)}
          >
            <ChoiceWords
              title={`${team.name} keeps it as it is today`}
              line="Until you send them the changes."
            />
          </TeamChoice>
          <TeamChoice
            isSelected={getsEveryChange}
            tabIndex={getsEveryChange ? 0 : -1}
            isDrawer={false}
            onSelect={() => setGetsEveryChange(true)}
          >
            <ChoiceWords
              title={`${team.name} gets every change`}
              line="As soon as it is saved, even half-finished."
            />
          </TeamChoice>
        </ChoiceGroup>
      </div>

      <div className="flex flex-col gap-2 md:items-end">
        {hasFailed ? <ShareFailed /> : null}
        <Button
          loading={isSharing}
          onClick={() => onShare({ capability, getsEveryChange })}
          className="max-md:w-full"
        >
          {team.name.length > LONGEST_NAME_ON_BUTTON
            ? "Share with this team"
            : `Share with ${team.name}`}
        </Button>
      </div>
    </fieldset>
  );
}

export function ShareFailed() {
  return (
    <Text
      variant="small"
      tone="error-strong"
      role="alert"
      className="max-md:text-center"
    >
      We couldn&apos;t share it. Try again.
    </Text>
  );
}

interface ChoiceWordsProps {
  title: string;
  line: string;
}

function ChoiceWords({ title, line }: ChoiceWordsProps) {
  return (
    <span className="flex min-w-0 flex-1 flex-col">
      <Text as="span" variant="body" weight="medium" className="break-words">
        {title}
      </Text>
      <Text as="span" variant="small" tone="muted">
        {line}
      </Text>
    </span>
  );
}
