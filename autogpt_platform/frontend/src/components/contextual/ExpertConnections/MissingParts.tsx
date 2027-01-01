import type { TeamExpert } from "@/app/api/__generated__/models/teamExpert";
import {
  nameParts,
  namePartsInSentence,
  waitingForParts,
  type MissingPart,
} from "@/components/contextual/SharedConnections/google-parts";
import { startSentence } from "@/components/molecules/TeamRow/helpers";
import { GOOGLE_PROVIDER } from "@/lib/google-access";

import { MissingService } from "./MissingService";
import { whatWaits, whoCan } from "./helpers";

interface Props {
  expert: TeamExpert;
  parts: MissingPart[];
  /** Whose Google it is: "Design", or the organization. */
  ownerName: string;
  /** The team, where a sentence says it. */
  teamName: string;
  canConnect: boolean;
  adminNames: string[];
}

/** Google is connected, but without something the expert needs. It can't be
 *  added to a connection that others use, so there is nothing to press. */
export function MissingParts({
  expert,
  parts,
  ownerName,
  teamName,
  canConnect,
  adminNames,
}: Props) {
  const names = namePartsInSentence(parts);
  const isOne = parts.length === 1;
  const them = isOne ? "it" : "them";
  const isUsable = !isOne || parts[0].isWhole;
  const isWithout = `${ownerName}'s Google is connected without ${names}.`;
  return (
    <MissingService
      provider={GOOGLE_PROVIDER}
      name={startSentence(nameParts(parts))}
      mark={`${expert.name} needs ${them}`}
      sentence={
        canConnect
          ? `${isWithout} ${whatWaits(waitingForParts(expert.workflows, parts), them)}`
          : `${isWithout} ${whoCan(adminNames, "connect one that allows it")}`
      }
      more={
        canConnect
          ? `${isOne ? "It" : "They"} can't be added to this connection yet. To use ${isUsable ? names : them} now, connect another Google account for ${teamName} and allow ${them} there.`
          : null
      }
    />
  );
}
