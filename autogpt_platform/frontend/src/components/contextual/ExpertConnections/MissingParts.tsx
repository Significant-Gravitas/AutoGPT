import type { TeamExpert } from "@/app/api/__generated__/models/teamExpert";
import {
  NAMES,
  namesOf,
  namePartsInSentence,
  type Gap,
} from "@/components/contextual/SharedConnections/google-parts";
import { startSentence } from "@/components/molecules/TeamRow/helpers";
import { GOOGLE_PROVIDER } from "@/lib/google-access";

import { MissingService } from "./MissingService";
import { whatWaits, whoCan } from "./helpers";

interface Props {
  expert: TeamExpert;
  gap: Gap;
  /** Which connection it is about: "Design's Google", with the account where
   *  there are several. */
  connectionName: string;
  /** The team, where a sentence says it. */
  teamName: string;
  canConnect: boolean;
  /** The plan has stopped, so nobody can connect anything for now. */
  isStopped: boolean;
  adminNames: string[];
}

/** Google is connected, but without something the expert needs. It can't be
 *  added to a connection that others use, so there is nothing to press. */
export function MissingParts({
  expert,
  gap: { parts, workflows },
  connectionName,
  teamName,
  canConnect,
  isStopped,
  adminNames,
}: Props) {
  const names = namePartsInSentence(parts);
  const isOne = parts.length === 1;
  const them = isOne ? "it" : "them";
  const isWithout = `${connectionName} is connected without ${names}.`;
  return (
    <MissingService
      provider={GOOGLE_PROVIDER}
      name={startSentence(NAMES.format(namesOf(parts)))}
      mark={`${expert.name} needs ${them}`}
      sentence={
        canConnect || isStopped
          ? `${isWithout} ${whatWaits(workflows, them)}`
          : `${isWithout} ${whoCan(adminNames, "connect another Google account that allows everything")}`
      }
      more={
        canConnect && !isStopped
          ? `${isOne ? "It" : "They"} can't be added to this connection yet. For now, connect another Google account for ${teamName} and allow everything Google asks for.`
          : null
      }
    />
  );
}
