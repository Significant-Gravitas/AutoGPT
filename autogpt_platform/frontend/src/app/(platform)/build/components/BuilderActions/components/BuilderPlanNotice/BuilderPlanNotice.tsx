import { PlanRenewalAction } from "@/app/(platform)/components/OrgPlanBanner/components/PlanRenewalAction/PlanRenewalAction";
import { getBannerCopy } from "@/app/(platform)/components/OrgPlanBanner/helpers";
import type { OrgPlanStatus } from "@/app/api/__generated__/models/orgPlanStatus";
import { Text } from "@/components/atoms/Text/Text";

interface Props {
  status: OrgPlanStatus | null;
}

// The organization banner's notice, compact above the builder's toolbar: the
// warning before the end date, the grace days, then why the workflow can't
// run, with Renew for those the banner offers it to.
export function BuilderPlanNotice({ status }: Props) {
  const copy = status ? getBannerCopy(status) : null;
  if (!copy) return null;

  return (
    <div
      role="status"
      data-testid="builder-plan-notice"
      className="max-w-[calc(100vw-2rem)] rounded-3xl bg-surface px-4 py-2 shadow-lg sm:max-w-xl"
    >
      <Text variant="small" tone="secondary" align="center">
        {copy.message}
        {copy.action ? <PlanRenewalAction action={copy.action} /> : null}
      </Text>
    </div>
  );
}
