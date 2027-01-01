import { PlanRenewalAction } from "@/app/(platform)/components/OrgPlanBanner/components/PlanRenewalAction/PlanRenewalAction";
import { getBannerCopy } from "@/app/(platform)/components/OrgPlanBanner/helpers";
import {
  planLineSentence,
  unsavedWorkSentence,
} from "@/app/(platform)/components/PlanLine/plan-line-words";
import { PlanLink } from "@/app/(platform)/components/PlanLine/PlanLink";
import { useChatWork } from "@/app/(platform)/components/PlanLine/useChatWork";
import type { OrgPlanStatus } from "@/app/api/__generated__/models/orgPlanStatus";
import { Text } from "@/components/atoms/Text/Text";
import type { StoppedPlan } from "@/services/org-team/plan-status";
import { useOrgWork } from "@/services/org-team/useOrgWork";
import { useUnsavedWork } from "../../../../hooks/useUnsavedWork";

interface Props {
  organizationID: string | null;
  status: OrgPlanStatus | null;
}

// The plan's line, compact above the builder's toolbar, once the plan has
// stopped. Before that, the organization banner's warning and its grace days.
export function BuilderPlanNotice({ organizationID, status }: Props) {
  const { stoppedPlan, orgName } = useOrgWork(organizationID);
  const copy = !stoppedPlan && status ? getBannerCopy(status) : null;
  if (!stoppedPlan && !copy) return null;

  return (
    <div
      role="status"
      data-testid="builder-plan-notice"
      // On a phone it stands clear of the zoom buttons beside it, whatever is
      // under it.
      className="w-64 rounded-3xl bg-surface px-4 py-2 shadow-lg sm:w-auto sm:max-w-xl"
    >
      <Text
        variant="small"
        tone="secondary"
        align="center"
        className="text-balance"
      >
        {stoppedPlan ? (
          <>
            <StoppedSentence
              plan={stoppedPlan}
              orgName={orgName}
              organizationID={organizationID}
            />{" "}
            <PlanLink plan={stoppedPlan} organizationID={organizationID} />
          </>
        ) : (
          copy?.message
        )}
        {copy?.action ? <PlanRenewalAction action={copy.action} /> : null}
      </Text>
    </div>
  );
}

interface StoppedSentenceProps {
  plan: StoppedPlan;
  orgName: string;
  organizationID: string | null;
}

// Reads the canvas only while the plan has stopped.
function StoppedSentence({
  plan,
  orgName,
  organizationID,
}: StoppedSentenceProps) {
  const { offReason: chatsOff } = useChatWork(organizationID);
  const unsaved = useUnsavedWork();
  return unsaved
    ? unsavedWorkSentence(plan, orgName, unsaved)
    : planLineSentence({
        plan,
        orgName,
        place: "page",
        areChatsOff: chatsOff !== null,
      });
}
