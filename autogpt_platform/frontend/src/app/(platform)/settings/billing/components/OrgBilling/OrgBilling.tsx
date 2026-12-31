"use client";

import { Skeleton } from "@/components/atoms/Skeleton/Skeleton";

import { BillingPage } from "./components/BillingPage";
import { BillingSides } from "./components/BillingSides";
import { MemberBilling } from "./components/MemberBilling/MemberBilling";
import { OrgSide } from "./components/OrgSide";
import { OwnSide } from "./components/OwnSide";
import { orgSideSentence, orgTabLabel } from "./helpers";
import { useOrgBilling } from "./useOrgBilling";

// Billing in a team organization: what the organization has and where it went
// for those who look after its plan, and the viewer's own use for everyone.
export function OrgBilling() {
  const billing = useOrgBilling();
  const { orgName, isRoleKnown, looksAfterPlan } = billing;

  if (!isRoleKnown)
    return (
      <BillingPage sentence={null} isSentenceLoading>
        <Skeleton className="h-72 w-full rounded-2xl" />
        <Skeleton className="h-72 w-full rounded-2xl" />
      </BillingPage>
    );

  if (!looksAfterPlan) return <MemberBilling billing={billing} />;

  return (
    <BillingPage
      sentence={orgSideSentence(orgName)}
      isPlanCardShown={billing.side === "org"}
    >
      <BillingSides
        side={billing.side}
        onSideChange={billing.setSide}
        own={<OwnSide billing={billing} />}
        label={orgTabLabel(orgName)}
      >
        <OrgSide billing={billing} />
      </BillingSides>
    </BillingPage>
  );
}
