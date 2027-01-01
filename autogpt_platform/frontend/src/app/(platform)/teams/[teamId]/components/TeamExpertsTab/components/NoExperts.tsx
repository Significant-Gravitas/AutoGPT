import { PlanLine } from "@/app/(platform)/components/PlanLine/PlanLine";
import { PlanLinkButton } from "@/app/(platform)/experts/components/PlanLinkButton";
import type { TeamResponse } from "@/app/api/__generated__/models/teamResponse";
import { TeamTile } from "@/components/atoms/TeamTile/TeamTile";
import { Text } from "@/components/atoms/Text/Text";
import { MARKETPLACE_EXPERTS_HREF } from "@/lib/constants";
import { useHireTargetStore } from "@/services/experts/hire-target";
import { useOrgWork } from "@/services/org-team/useOrgWork";

import { teamInSentence } from "../../../../helpers";

interface Props {
  team: TeamResponse;
  orgID: string;
  orgName: string;
  canHire: boolean;
  // Who does, for somebody who may not manage the team's experts.
  managed: string | null;
}

const BOX = "rounded-2xl border border-dashed border-border-strong";

export function NoExperts({ team, orgID, orgName, canHire, managed }: Props) {
  const { offReason } = useOrgWork(orgID);
  const chooseTarget = useHireTargetStore((state) => state.choose);
  if (team.is_default)
    return (
      <div className={`${BOX} px-4 py-5`}>
        <Text variant="body" tone="secondary">
          {team.name} has no experts yet. An expert for everyone at {orgName} is
          not possible yet.
        </Text>
      </div>
    );
  const line = canHire
    ? `Hire one and everyone in ${teamInSentence(team.name, "the team")} will see it.`
    : managed;
  return (
    <div className={`${BOX} flex flex-col items-center gap-4 px-6 py-10`}>
      <TeamTile
        teamId={team.id}
        name={team.name}
        isDefault={false}
        size="large"
      />
      <div className="flex max-w-80 flex-col gap-1 text-center">
        <Text variant="large" as="h2" weight="medium" className="break-words">
          {team.name} has no experts yet
        </Text>
        {line ? (
          <Text variant="body" tone="secondary">
            {line}
          </Text>
        ) : null}
      </div>
      {canHire ? (
        <PlanLinkButton
          href={MARKETPLACE_EXPERTS_HREF}
          variant="secondary"
          offReason={offReason}
          onClick={() => chooseTarget({ orgID, ids: [team.id] })}
        >
          Hire expert
        </PlanLinkButton>
      ) : null}
      {canHire && offReason ? <PlanLine organizationID={orgID} /> : null}
    </div>
  );
}
