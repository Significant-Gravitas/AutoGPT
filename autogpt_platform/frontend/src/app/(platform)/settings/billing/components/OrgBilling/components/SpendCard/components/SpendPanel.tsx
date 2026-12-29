import { ArrowLeft01Icon, ArrowRight01Icon } from "@hugeicons/core-free-icons";
import { useRef } from "react";

import { Button } from "@/components/atoms/Button/Button";
import { Icon } from "@/components/atoms/Icon/Icon";
import { Text } from "@/components/atoms/Text/Text";

import { CHARGES_ID, showCard } from "../../../helpers";
import { personKey } from "../spend-scope";
import { placeName } from "../spend-words";
import type { useSpendCard } from "../useSpendCard";
import { PersonDetail, PersonHeading } from "./PersonDetail";
import { SidePanel } from "./SidePanel";
import { TeamDetail, TeamHeading } from "./TeamDetail";

interface Props {
  card: ReturnType<typeof useSpendCard>;
  orgName: string;
  // The list outside holds people, so a person has no team to go back to.
  startsWithPerson: boolean;
}

// A team opened to its people, and a person opened to their teams, in one
// panel with a way back.
export function SpendPanel({ card, orgName, startsWithPerson }: Props) {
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
  const { isGeneral, isPrivate } = card.describeTeam(openedTeam.team_id);
  const whole = card.seesEveryTeam
    ? { cents: card.cents, of: `${orgName}'s total` }
    : null;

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
        <>
          <TeamDetail
            key={openedTeam.team_id}
            team={openedTeam}
            onOpenPerson={(one) =>
              open({ team: opened?.team ?? "", person: personKey(one) })
            }
          />
          {card.seesEveryTeam ? (
            <Button
              variant="secondary"
              size="small"
              className="mt-4 w-full"
              rightIcon={<Icon icon={ArrowRight01Icon} size={16} />}
              onClick={() => {
                goesToCharges.current = true;
                closePanel();
              }}
            >
              Every charge at {orgName}
            </Button>
          ) : null}
        </>
      )}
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
