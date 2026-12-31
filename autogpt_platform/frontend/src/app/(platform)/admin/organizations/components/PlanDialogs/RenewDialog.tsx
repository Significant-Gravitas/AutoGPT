"use client";

import type { OrgPlanSummary } from "@/app/api/__generated__/models/orgPlanSummary";
import type { OrgPlanView } from "@/app/api/__generated__/models/orgPlanView";
import { Text } from "@/components/atoms/Text/Text";
import { getPlanName } from "../../../users/helpers";
import { formatLastDay } from "../../dates";
import { keepPlan } from "../../plan";
import { nameInTitle } from "../CustomerSetups/names";
import { NowAfterHeader, NowAfterRow } from "../NowAfter";
import { OrganizationHead } from "../OrganizationHead";
import { StaffDialog } from "../StaffDialog";
import { describeDistance } from "./helpers";
import { useSavePlan } from "./useSavePlan";

interface Props {
  org: OrgPlanSummary;
  plan: OrgPlanView;
  endsAt: Date;
  onOpenPlan: () => void;
  onClose: () => void;
}

export function RenewDialog({ org, plan, endsAt, onOpenPlan, onClose }: Props) {
  const saving = useSavePlan({ org, onClose });
  const seats = plan.seats.toLocaleString("en-US");
  const nextLastDay = formatLastDay(endsAt);

  function renew() {
    saving.save(
      keepPlan(plan, { ends_at: endsAt }),
      `Renewed ${org.name} to ${nextLastDay}.`,
      plan.in_effect
        ? undefined
        : "It works again for its members within five minutes.",
    );
  }

  return (
    <StaffDialog
      title={`Renew ${nameInTitle(org.name)} for a year?`}
      maxWidth="38rem"
      error={saving.error}
      keepLabel="Open the plan"
      onKeep={onOpenPlan}
      actionLabel={`Renew to ${nextLastDay}`}
      isSending={saving.isSending}
      onAction={renew}
      onClose={onClose}
    >
      <OrganizationHead org={org} />
      <div className="flex flex-col">
        <NowAfterHeader />
        <div className="flex flex-col divide-y divide-separator">
          <NowAfterRow label="Tier" now={getPlanName(plan.tier)}>
            <After>{getPlanName(plan.tier)}</After>
          </NowAfterRow>
          <NowAfterRow
            label="Seats"
            now={seats}
            note={`${org.seats_in_use.toLocaleString("en-US")} in use`}
          >
            <After>{seats}</After>
          </NowAfterRow>
          <NowAfterRow
            label="Last day"
            now={plan.ends_at ? formatLastDay(plan.ends_at) : "No last day"}
            note={plan.ends_at ? describeDistance(plan.ends_at) : undefined}
            change="more"
          >
            <After>{nextLastDay}</After>
          </NowAfterRow>
        </div>
      </div>
      <Text variant="body" tone="secondary">
        One change: the last day moves a year on. Tier and seats stay as they
        are. To change those too, open the plan.
      </Text>
    </StaffDialog>
  );
}

function After({ children }: { children: string }) {
  return (
    <Text variant="body" weight="medium">
      {children}
    </Text>
  );
}
