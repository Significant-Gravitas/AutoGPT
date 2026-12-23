import type { OrgPlanResponse } from "@/app/api/__generated__/models/orgPlanResponse";
import { Badge } from "@/components/atoms/Badge/Badge";
import { Link } from "@/components/atoms/Link/Link";
import { Text } from "@/components/atoms/Text/Text";
import { RENEW_PLAN_URL } from "@/services/org-team/plan-status";

import { describePlan, lastDayText, seatsText } from "../helpers";

interface Props {
  plan: OrgPlanResponse;
  orgName: string;
}

export function TeamPlanCard({ plan, orgName }: Props) {
  const view = describePlan(plan, orgName);
  const seats = seatsText(plan);
  const lastDay = lastDayText(plan);

  return (
    <section
      aria-label="Your organization's plan"
      className="flex flex-col gap-4 rounded-2xl border border-border-base bg-surface p-6"
      data-testid="team-plan"
    >
      <div className="flex flex-col gap-2">
        <div className="flex flex-wrap items-center gap-2">
          <Text variant="large" weight="semibold" as="h2">
            {view.title}
          </Text>
          {view.badge ? (
            <Badge variant={view.badge.variant} size="small">
              {view.badge.label}
            </Badge>
          ) : null}
        </div>
        <Text variant="body" tone="body">
          {view.message}
        </Text>
      </div>

      {seats || lastDay ? (
        <dl className="flex flex-wrap gap-x-10 gap-y-3 border-t border-separator pt-4">
          {seats ? <Fact name="Seats" value={seats} /> : null}
          {lastDay ? <Fact name="Last day" value={lastDay} /> : null}
        </dl>
      ) : null}

      {view.manage ? (
        <div className="border-t border-separator pt-4">
          <Text variant="body" tone="secondary" className="break-words">
            {plan.can_renew ? (
              <>
                AutoGPT sets up your organization&apos;s plan.{" "}
                <Link href={RENEW_PLAN_URL} variant="secondary">
                  Contact us
                </Link>{" "}
                {view.manage.contactFor}
              </>
            ) : (
              `Your organization's owner${plan.owner_name ? ` (${plan.owner_name})` : ""}, admins and billing managers look after its plan. Ask one of them ${view.manage.askFor}.`
            )}
          </Text>
        </div>
      ) : null}
    </section>
  );
}

interface FactProps {
  name: string;
  value: string;
}

function Fact({ name, value }: FactProps) {
  return (
    <div className="flex flex-col gap-0.5">
      <Text variant="small" tone="muted" as="dt">
        {name}
      </Text>
      <Text variant="body" weight="medium" as="dd">
        {value}
      </Text>
    </div>
  );
}
