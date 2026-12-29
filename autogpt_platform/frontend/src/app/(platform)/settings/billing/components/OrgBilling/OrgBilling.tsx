"use client";

import { Skeleton } from "@/components/atoms/Skeleton/Skeleton";
import {
  TabsLine,
  TabsLineContent,
  TabsLineList,
  TabsLineTrigger,
} from "@/components/molecules/TabsLine/TabsLine";

import { BillingHeader } from "./components/BillingHeader";
import { OrgSide } from "./components/OrgSide";
import { OwnSide } from "./components/OwnSide";
import { memberSentence, orgSideSentence, orgTabLabel } from "./helpers";
import { useOrgBilling } from "./useOrgBilling";

// Billing in a team organization: what the organization has and where it went
// for those who look after its plan, and the viewer's own use for everyone.
export function OrgBilling() {
  const billing = useOrgBilling();
  const { orgName, ownerName, isRoleKnown, looksAfterPlan } = billing;

  if (!isRoleKnown)
    return (
      <Page sentence={null}>
        <Skeleton className="h-72 w-full rounded-2xl" />
        <Skeleton className="h-72 w-full rounded-2xl" />
      </Page>
    );

  if (!looksAfterPlan)
    return (
      <Page sentence={memberSentence(orgName, ownerName)}>
        <OwnSide billing={billing} />
      </Page>
    );

  return (
    <Page
      sentence={orgSideSentence(orgName)}
      isPlanCardShown={billing.side === "org"}
    >
      <TabsLine
        variant="compact"
        value={billing.side}
        onValueChange={billing.setSide}
      >
        <div className="w-full sm:w-80">
          <TabsLineList>
            <TabsLineTrigger value="org">
              {orgTabLabel(orgName)}
            </TabsLineTrigger>
            <TabsLineTrigger value="you">Your use</TabsLineTrigger>
          </TabsLineList>
        </div>
        <TabsLineContent value="org" className="mt-5">
          <OrgSide billing={billing} />
        </TabsLineContent>
        <TabsLineContent value="you" className="mt-5">
          <OwnSide billing={billing} />
        </TabsLineContent>
      </TabsLine>
    </Page>
  );
}

interface PageProps {
  sentence: string | null;
  isPlanCardShown?: boolean;
  children: React.ReactNode;
}

function Page({ sentence, isPlanCardShown = true, children }: PageProps) {
  return (
    <div className="mx-auto flex w-full max-w-[900px] flex-col gap-5 pb-8 sm:px-6">
      <BillingHeader sentence={sentence} isPlanCardShown={isPlanCardShown} />
      {children}
    </div>
  );
}
