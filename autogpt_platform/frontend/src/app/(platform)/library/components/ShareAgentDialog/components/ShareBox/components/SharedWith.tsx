import type { GrantResponse } from "@/app/api/__generated__/models/grantResponse";
import type { GraphModel } from "@/app/api/__generated__/models/graphModel";
import type { OrgMemberResponse } from "@/app/api/__generated__/models/orgMemberResponse";
import { Text } from "@/components/atoms/Text/Text";
import type { Team } from "@/services/org-team/store";

import type { SharedRow, WorkflowOwner } from "../../../helpers";
import type { ShareActions } from "../useShareActions";
import { BoxLabel } from "./BoxLabel";
import { GrantRow } from "./GrantRow";
import { OwnerRow } from "./OwnerRow";

const COUNTED_ABOVE = 3;

interface Props {
  owner: WorkflowOwner;
  rows: SharedRow[];
  teams: Team[];
  versions: GraphModel[];
  members: OrgMemberResponse[];
  organizationName: string;
  /** Whether they may share and change a share, beside stopping one. */
  mayShare: boolean;
  /** For someone who can't undo a stop: who can. */
  whoCanShareAgain: string | null;
  actions: ShareActions;
}

export function SharedWith({
  owner,
  rows,
  teams,
  versions,
  members,
  organizationName,
  mayShare,
  whoCanShareAgain,
  actions,
}: Props) {
  const having = rows.filter((row) => !row.isStopped).length;
  const teamCount = having + (owner.team ? 1 : 0);
  const teamOf = (grant: GrantResponse) =>
    teams.find(({ id }) => id === grant.principal_id) ?? null;

  return (
    <section className="flex flex-col gap-1" aria-label="Shared with">
      <div className="flex items-baseline gap-2">
        <BoxLabel>Shared with</BoxLabel>
        {teamCount > COUNTED_ABOVE ? (
          <Text variant="small" tone="muted" as="span">
            {teamCount} teams
          </Text>
        ) : null}
      </div>
      <ul className="flex flex-col divide-y divide-separator">
        <OwnerRow owner={owner} organizationName={organizationName} />
        {rows.map(({ grant, isStopped, since }) => (
          <GrantRow
            key={grant.principal_id}
            grant={grant}
            isStopped={isStopped}
            since={since}
            team={teamOf(grant)}
            versions={versions}
            members={members}
            organizationName={organizationName}
            mayShare={mayShare}
            whoCanShareAgain={whoCanShareAgain}
            actions={actions}
          />
        ))}
      </ul>
    </section>
  );
}
