import { Mail01Icon } from "@hugeicons/core-free-icons";

import type { OrgPlanResponse } from "@/app/api/__generated__/models/orgPlanResponse";
import { Badge } from "@/components/atoms/Badge/Badge";
import { Button } from "@/components/atoms/Button/Button";
import { Text } from "@/components/atoms/Text/Text";
import { useNowMinute } from "@/hooks/useNowMinute";
import { useOrgPeople } from "@/services/org-team/useOrgPeople";

import {
  emailButton,
  needsAttention,
} from "@/components/contextual/PlanContact/email-button";
import { useEmailAddress } from "../../../PlanContact/useEmailAddress";
import { PlanFacts } from "./PlanFacts";
import { describePlan, updatedText } from "./plan-words";

interface Props {
  plan: OrgPlanResponse;
  orgName: string;
  updatedAt: number;
}

export function PlanCard({ plan, orgName, updatedAt }: Props) {
  const now = useNowMinute();
  const { need, openEmail } = useEmailAddress();
  // The email names the people, so it opens once they are here.
  const isEmailComing = useOrgPeople().isLoading && need !== null;
  const { title, badge, message } = describePlan(plan, orgName, new Date(now));
  const email = emailButton(plan);

  return (
    <section
      aria-label="Your organization's plan"
      className="flex flex-col gap-4 rounded-2xl border border-border-base bg-surface p-5 sm:p-6"
      data-testid="team-plan"
    >
      <div className="flex flex-col gap-2">
        <div className="flex flex-wrap items-center gap-2">
          <Text variant="large" weight="semibold" as="h2">
            {title}
          </Text>
          {badge ? (
            <Badge variant={badge.variant} size="small">
              {badge.label}
            </Badge>
          ) : null}
          <Text variant="small" tone="muted" as="span" className="ml-auto">
            {updatedText(updatedAt, now)}
          </Text>
        </div>
        <Text variant="body" tone="body" className="break-words">
          {message}
        </Text>
      </div>
      {plan.can_renew && needsAttention(plan) ? (
        <div className="flex flex-wrap items-center gap-x-4 gap-y-2">
          <Button
            size="small"
            leadingIcon={Mail01Icon}
            className="max-sm:w-full"
            loading={isEmailComing}
            onClick={() => openEmail(email.need)}
          >
            {email.label}
          </Button>
          <Text variant="small" tone="secondary">
            Opens already written, to sales@agpt.co.
          </Text>
        </div>
      ) : null}
      {plan.can_renew && plan.state !== "not_required" ? (
        <PlanFacts plan={plan} orgName={orgName} />
      ) : null}
    </section>
  );
}
