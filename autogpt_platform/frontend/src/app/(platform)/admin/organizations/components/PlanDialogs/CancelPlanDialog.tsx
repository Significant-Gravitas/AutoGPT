"use client";

import { OrgPlanInputStatus } from "@/app/api/__generated__/models/orgPlanInputStatus";
import type { OrgPlanSummary } from "@/app/api/__generated__/models/orgPlanSummary";
import type { OrgPlanView } from "@/app/api/__generated__/models/orgPlanView";
import { Text } from "@/components/atoms/Text/Text";
import { useState } from "react";
import { getPlanName, pluralize } from "../../../users/helpers";
import { formatDollars } from "../../dollars";
import { keepPlan } from "../../plan";
import { fitsButton, nameInTitle, possessive } from "../CustomerSetups/names";
import { NowAfterHeader, NowAfterRow } from "../NowAfter";
import { OrganizationHead } from "../OrganizationHead";
import { StaffDialog } from "../StaffDialog";
import { TypedName } from "../TypedName";
import { useSavePlan } from "./useSavePlan";

interface Props {
  org: OrgPlanSummary;
  plan: OrgPlanView;
  onClose: () => void;
}

export function CancelPlanDialog({ org, plan, onClose }: Props) {
  const [isNameTyped, setIsNameTyped] = useState(false);
  const saving = useSavePlan({ org, onClose });
  const free = Math.max(0, plan.seats - org.seats_in_use);
  const rows = [
    {
      label: "Plan",
      now: `${getPlanName(plan.tier)}, ${plan.in_effect ? "in effect" : "not in effect"}`,
      after: "Canceled",
      isLoss: true,
    },
    {
      label: "Members",
      now: plan.in_effect ? "Work as usual" : "Read only",
      note: pluralize(org.members, "member"),
      // Until the page that members see says that the plan was canceled.
      after: `Meet the paywall in ${org.name}`,
    },
    {
      label: "Inviting",
      now: `${pluralize(free, "seat")} free`,
      note: `${pluralize(org.pending_invitations, "invitation")} pending`,
      after: "Nobody can be invited or accept",
    },
    {
      label: "Kept",
      now: `${formatDollars(org.balance)} of credits`,
      note: "Members and workflows",
      after: "All kept. A new plan brings it back",
    },
  ];

  return (
    <StaffDialog
      title={`Cancel ${possessive(nameInTitle(org.name))} plan?`}
      maxWidth="38rem"
      error={saving.error}
      keepLabel="Keep the plan"
      actionLabel={
        fitsButton(org.name)
          ? `Cancel ${possessive(org.name)} plan`
          : "Cancel this plan"
      }
      isDestructive
      isOff={!isNameTyped}
      isSending={saving.isSending}
      onAction={() =>
        saving.save(
          keepPlan(plan, { status: OrgPlanInputStatus.canceled }),
          `Canceled ${possessive(org.name)} plan.`,
        )
      }
      onClose={onClose}
      needed={
        <TypedName
          name={org.name}
          label={`Type ${org.name} to cancel its plan`}
          disabled={saving.isSending}
          onChange={setIsNameTyped}
        />
      }
    >
      <OrganizationHead org={org} />
      <div className="flex flex-col">
        <NowAfterHeader />
        <div className="flex flex-col divide-y divide-separator">
          {rows.map(({ label, now, note, after, isLoss }) => (
            <NowAfterRow key={label} label={label} now={now} note={note}>
              <Text
                variant="body"
                weight="medium"
                tone={isLoss ? "error-strong" : undefined}
                className="break-words"
              >
                {after}
              </Text>
            </NowAfterRow>
          ))}
        </div>
      </div>
    </StaffDialog>
  );
}
