"use client";

import { PlusSignIcon } from "@hugeicons/core-free-icons";

import { teamInSentence } from "@/app/(platform)/teams/helpers";
import { joinNames, personName } from "@/app/(platform)/teams/people";
import { Button } from "@/components/atoms/Button/Button";
import { Text } from "@/components/atoms/Text/Text";
import { ReadOnlyReasonTooltip } from "@/components/atoms/Tooltip/ReadOnlyReasonTooltip";
import { MissingService } from "@/components/contextual/ExpertConnections/MissingService";
import type { ConnectOwner } from "@/components/contextual/IntegrationsPanel/components/ConnectServiceDialog/owner/ConnectOwner";

import {
  NEEDS_YOUR_OWN,
  couldNotLoad,
  isUnreadFor,
  teamOf,
  type RunPlace,
} from "./helpers";
import { useConnectsFor } from "./useConnectsFor";
import { useWhoConnects } from "./useWhoConnects";

interface Props {
  place: RunPlace;
  provider: string;
  serviceName: string;
  isOptional: boolean;
  /** What the one that is there lacks. */
  short: string | undefined;
  /** Why nothing new can be connected. */
  offReason: string | null;
  /** Whether others could be given a connection that serves here. */
  isShareable: boolean;
  onAdd: () => void;
  onConnectFor: (owner: ConnectOwner) => void;
}

/** A service nobody has connected for this run: who can, or a way to for
 *  somebody who may, and the person's own way out. */
export function MissingConnection({
  place,
  provider,
  serviceName,
  isOptional,
  short,
  offReason,
  isShareable,
  onAdd,
  onConnectFor,
}: Props) {
  const receiver = useConnectsFor(place);
  const people = useWhoConnects(place);
  const owner = place.team ? teamOf(place, "The team") : place.orgName;
  const who =
    people && people.length > 0 && people.length < 3
      ? joinNames(people.map(personName), "or")
      : people && place.team
        ? "A team admin"
        : null;
  const can = short
    ? `can connect another ${serviceName} account that allows everything.`
    : "can.";

  const isUnknown = isUnreadFor(provider, place);
  const isOwnOnly = place.ownOnly === provider;
  const connectsFor = isShareable && !isUnknown && !isOwnOnly ? receiver : null;
  const sentence = isUnknown
    ? couldNotLoad(place)
    : isOwnOnly
      ? NEEDS_YOUR_OWN
      : [short ?? `${owner} hasn't connected it.`, who && `${who} ${can}`]
          .filter(Boolean)
          .join(" ");

  return (
    <MissingService
      provider={provider}
      mark={isOptional ? "Optional" : isUnknown ? null : "Missing"}
      isNeeded={!isOptional}
      sentence={sentence}
    >
      <div className="flex flex-wrap items-start gap-x-2 gap-y-3">
        {connectsFor ? (
          <ReadOnlyReasonTooltip reason={offReason}>
            <Button
              type="button"
              variant="secondary"
              size="small"
              disabled={offReason !== null}
              leadingIcon={PlusSignIcon}
              onClick={() => onConnectFor(connectsFor)}
            >
              Connect for {teamInSentence(connectsFor.name)}
            </Button>
          </ReadOnlyReasonTooltip>
        ) : null}
        <div className="flex flex-col items-start gap-1.5">
          <ReadOnlyReasonTooltip reason={offReason}>
            <Button
              type="button"
              variant="secondary"
              size="small"
              disabled={offReason !== null}
              leadingIcon={PlusSignIcon}
              onClick={onAdd}
            >
              Connect my own {serviceName}
            </Button>
          </ReadOnlyReasonTooltip>
          <Text variant="small" tone="muted">
            Only you could use it.
          </Text>
        </div>
      </div>
    </MissingService>
  );
}
