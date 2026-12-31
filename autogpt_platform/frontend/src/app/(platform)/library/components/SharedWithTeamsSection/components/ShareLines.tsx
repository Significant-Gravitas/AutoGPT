import { Fragment, type ReactNode } from "react";

import type { ReceivedGrantResponse } from "@/app/api/__generated__/models/receivedGrantResponse";
import { formatDayInSentence } from "@/lib/utils/time";

import { GrantCapability } from "../../ShareAgentDialog/helpers";

interface Props {
  grant: ReceivedGrantResponse;
  /** Whoever shared it, if the server names them. */
  sharer: string | null | undefined;
  now: Date;
}

/** "Design can run it · from Nicholas, Dec 11 · starts by itself" */
export function ReceiverLine({
  grant,
  teamName,
  sharer,
  now,
}: Props & { teamName: string }) {
  const day = formatDayInSentence(grant.created_at, now);
  const can = grant.capability === GrantCapability.Execute ? "run" : "view";
  return joined(
    <>
      <bdi>{teamName}</bdi> can {can} it
    </>,
    sharer ? (
      <>
        from <bdi>{sharer}</bdi>, {day}
      </>
    ) : (
      `shared ${day}`
    ),
    grant.has_external_trigger && "starts by itself",
  );
}

/** The same on the receiving team's own page, which names whose it is instead:
 *  "From Platform · Nicholas shared it Dec 11 · view only". The server leaves
 *  out the name of a team the person may not see. */
export function TeamPageLine({ grant, sharer, now }: Props) {
  const day = formatDayInSentence(grant.created_at, now);
  const from = grant.from_team_name;
  return joined(
    from && (
      <>
        From <bdi>{from}</bdi>
      </>
    ),
    sharer ? (
      <>
        <bdi>{sharer}</bdi> shared it {day}
      </>
    ) : (
      `${from ? "shared" : "Shared"} ${day}`
    ),
    grant.capability !== GrantCapability.Execute && "view only",
    grant.has_external_trigger && "starts by itself",
  );
}

function joined(...parts: ReactNode[]) {
  return parts.filter(Boolean).map((part, index) => (
    <Fragment key={index}>
      {index > 0 ? " · " : null}
      {part}
    </Fragment>
  ));
}
