import { ArrowLeft01Icon, ArrowRight01Icon } from "@hugeicons/core-free-icons";
import { useRef } from "react";

import { Button } from "@/components/atoms/Button/Button";
import { Icon } from "@/components/atoms/Icon/Icon";
import { Text } from "@/components/atoms/Text/Text";

import { CHARGES_ID, showCard, type ManagedTeam } from "../../../helpers";
import {
  chargesKey,
  everyChargeLabel,
  type ChargesScope,
} from "../../ChargesCard/charges-scope";
import { personKey } from "../spend-scope";
import { placeName } from "../spend-words";
import type { useSpendCard } from "../useSpendCard";
import { PanelCharges } from "./PanelCharges";
import { PersonDetail, PersonHeading } from "./PersonDetail";
import { SidePanel } from "./SidePanel";
import { TeamDetail, TeamHeading } from "./TeamDetail";

interface Props {
  card: ReturnType<typeof useSpendCard>;
  orgName: string;
  // The list outside holds people, so a person has no team to go back to.
  startsWithPerson: boolean;
  teams?: ManagedTeam[];
  onShowCharges: (scope: ChargesScope) => void;
}

// A team opened to its people, and a person opened to their teams, in one
// panel with a way back.
export function SpendPanel({
  card,
  orgName,
  startsWithPerson,
  teams,
  onShowCharges,
}: Props) {
  const { opened, openedTeam, isPanelOpen, open, closePanel, spendDays } = card;
  const goesToCharges = useRef(false);
  const person =
    openedTeam?.people.find((one) => personKey(one) === opened?.person) ?? null;

  function handleClosed(event: Event) {
    if (!goesToCharges.current) return;
    goesToCharges.current = false;
    event.preventDefault();
    showCard(CHARGES_ID);
  }

  if (!openedTeam) return null;
  const { isGeneral, isPrivate } = card.describeTeam(openedTeam);
  const whole = card.seesEveryTeam
    ? { cents: card.cents, of: `${orgName}'s total` }
    : null;

  const team = { id: openedTeam.team_id, name: placeName(openedTeam, orgName) };
  // A person's charges in all their teams, or in the one team the list is of.
  // Without an id theirs can't be told from the others' in the team.
  function chargesShown(): ChargesScope | null {
    if (!person) return { team, person: null };
    if (!person.user_id) return null;
    return {
      team: startsWithPerson ? team : null,
      person: {
        id: person.user_id,
        name: person.name ?? "",
        isYou: person.is_you,
      },
    };
  }
  const scope = chargesShown();
  // The viewer's own newest charges can all be in teams they don't manage, so
  // theirs are asked for in the opened team alone.
  const isInOpenedTeam = teams !== undefined && scope?.person?.isYou === true;
  const latestScope = scope && isInOpenedTeam ? { ...scope, team } : scope;

  return (
    <SidePanel
      isOpen={isPanelOpen}
      onClose={closePanel}
      onClosed={handleClosed}
      above={
        person && !startsWithPerson ? (
          <BackButton
            label={placeName(openedTeam, orgName)}
            onClick={() => open({ team: opened?.team ?? "", person: null })}
          />
        ) : null
      }
      heading={
        person ? (
          <PersonHeading
            person={person}
            teams={card.teams}
            when={spendDays.days.when}
            managedNames={card.seesEveryTeam ? null : card.managedNames}
          />
        ) : (
          <TeamHeading
            team={openedTeam}
            orgName={orgName}
            isGeneral={isGeneral}
            isPrivate={isPrivate}
            when={spendDays.days.when}
            whole={whole}
          />
        )
      }
    >
      {person ? (
        <PersonDetail
          person={person}
          teams={card.teams}
          orgName={orgName}
          describeTeam={card.describeTeam}
        />
      ) : (
        <TeamDetail
          key={openedTeam.team_id}
          team={openedTeam}
          onOpenPerson={(one) =>
            open({ team: opened?.team ?? "", person: personKey(one) })
          }
        />
      )}
      {scope && latestScope ? (
        <>
          <PanelCharges
            key={chargesKey(latestScope, spendDays.days)}
            scope={latestScope}
            days={spendDays.days}
            heading={
              isInOpenedTeam
                ? `Latest charges in ${team.name}`
                : "Latest charges"
            }
          />
          <Button
            variant="secondary"
            size="small"
            className="mt-4 w-full"
            rightIcon={<Icon icon={ArrowRight01Icon} size={16} />}
            onClick={() => {
              goesToCharges.current = true;
              onShowCharges(scope);
              closePanel();
            }}
          >
            <span className="truncate">{everyChargeLabel(scope)}</span>
          </Button>
        </>
      ) : null}
    </SidePanel>
  );
}

function BackButton({
  label,
  onClick,
}: {
  label: string;
  onClick: () => void;
}) {
  return (
    <button
      type="button"
      onClick={onClick}
      className="mb-3 flex max-w-full items-center gap-1 rounded-sm focus-visible:ring-2 focus-visible:ring-focus focus-visible:outline-none"
    >
      <Icon
        icon={ArrowLeft01Icon}
        size={16}
        tone="secondary"
        className="shrink-0"
      />
      <span className="sr-only">Back to </span>
      <Text
        variant="small"
        weight="medium"
        tone="secondary"
        as="span"
        className="truncate"
      >
        {label}
      </Text>
    </button>
  );
}
