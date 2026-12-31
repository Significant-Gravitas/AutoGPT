import type { OrgPlanResponse } from "@/app/api/__generated__/models/orgPlanResponse";
import { Badge } from "@/components/atoms/Badge/Badge";
import { Text } from "@/components/atoms/Text/Text";
import { useNowMinute } from "@/hooks/useNowMinute";
import { useOrgPeople } from "@/services/org-team/useOrgPeople";

import { AskOwner } from "@/components/contextual/PlanContact/AskOwner";
import { nameOnRecord } from "@/components/contextual/PlanContact/message";
import { ITS_OWNER } from "../../helpers";
import { describeStoppedPlan } from "../../member-words";
import { StoppedAndKept } from "../PlanCard/StoppedAndKept";
import { WhoCanRenew } from "./WhoCanRenew";

interface Props {
  plan: OrgPlanResponse;
  orgName: string;
}

// A plan that has ended, was canceled or is missing, for those who can't renew
// it: what it means for them, and whom to ask.
export function StoppedPlanCard({ plan, orgName }: Props) {
  const people = useOrgPeople();
  const { name, badge, headline, message } = describeStoppedPlan(
    plan,
    orgName,
    new Date(useNowMinute()),
  );
  const isEnded = plan.state === "ended";
  const ownerName = nameOnRecord(plan.owner_name);
  const owner = ownerName ? `${ownerName}, ${orgName}'s owner,` : ITS_OWNER;

  return (
    <section
      aria-label="Your organization's plan"
      className="flex flex-col gap-5 rounded-2xl border border-border-base bg-surface p-5 sm:p-6"
      data-testid="team-plan"
    >
      <div className="flex flex-col gap-1">
        <div className="flex flex-wrap items-center gap-2">
          <Text variant="small" weight="medium" tone="secondary" as="span">
            {name}
          </Text>
          {badge ? (
            <Badge variant={badge.variant} size="small">
              {badge.label}
            </Badge>
          ) : null}
        </div>
        <Text variant="large" weight="semibold" as="h2" className="break-words">
          {headline}
        </Text>
        <Text variant="body" tone="body" className="break-words">
          {message}
        </Text>
      </div>
      {isEnded ? <WhoCanRenew people={people} /> : null}
      <div className="flex flex-wrap items-center gap-x-4 gap-y-2">
        <AskOwner look="prominent" />
        {plan.state === "none" && plan.owner_name ? (
          <Text variant="small" tone="secondary">
            {`${owner} can ask AutoGPT for one.`}
          </Text>
        ) : null}
      </div>
      {isEnded ? <StoppedAndKept memberCount={people.members.length} /> : null}
    </section>
  );
}
