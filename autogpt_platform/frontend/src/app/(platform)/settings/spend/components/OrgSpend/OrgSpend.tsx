import type { ReactNode } from "react";

import { Skeleton } from "@/components/atoms/Skeleton/Skeleton";
import { Text } from "@/components/atoms/Text/Text";
import { ErrorCard } from "@/components/molecules/ErrorCard/ErrorCard";

import { BillingSides } from "../../../billing/components/OrgBilling/components/BillingSides";
import { ClosingLine } from "../../../billing/components/OrgBilling/components/ClosingLine";
import { SpendAndCharges } from "../../../billing/components/OrgBilling/components/SpendAndCharges";
import { WorkAndCharges } from "../../../billing/components/OrgBilling/components/WorkAndCharges";
import {
  orgTabLabel,
  teamSideClosing,
  teamTabLabel,
} from "../../../billing/components/OrgBilling/helpers";
import {
  CREDITS_CLOSING,
  everyonesSentence,
  ownSentence,
  teamsSentence,
} from "./helpers";
import { useOrgSpendPage } from "./useOrgSpendPage";

// Billing's page without everything about a plan, from the same pieces.
export function OrgSpend() {
  const spend = useOrgSpendPage();
  const { orgName, managing } = spend;

  if (spend.isLoading || managing.state === "loading")
    return (
      <Page sentence={null} isSentenceLoading>
        <Skeleton className="h-72 w-full rounded-2xl" />
        <Skeleton className="h-72 w-full rounded-2xl" />
      </Page>
    );
  if (spend.isError)
    return (
      <Page sentence={null}>
        <ErrorCard context="where the credits went" onRetry={spend.retry} />
      </Page>
    );

  const own = (
    <div className="flex flex-col gap-5">
      <WorkAndCharges
        orgName={orgName}
        scrollsIntoView={false}
        hasPlans={false}
      />
    </div>
  );
  if (!spend.seesEverything && managing.state === "none")
    return <Page sentence={ownSentence(orgName)}>{own}</Page>;

  const teams = managing.state === "none" ? undefined : managing;
  return (
    <Page sentence={teams ? teamsSentence(teams) : everyonesSentence(orgName)}>
      <BillingSides
        side={spend.side}
        onSideChange={spend.setSide}
        label={teams ? teamTabLabel(teams) : orgTabLabel(orgName)}
        own={own}
      >
        <div className="flex flex-col gap-5">
          <SpendAndCharges
            orgName={orgName}
            managing={teams}
            scrollsIntoView={false}
          />
          <ClosingLine>
            {teams ? teamSideClosing(teams) : CREDITS_CLOSING}
          </ClosingLine>
        </div>
      </BillingSides>
    </Page>
  );
}

interface PageProps {
  sentence: string | null;
  isSentenceLoading?: boolean;
  children: ReactNode;
}

function Page({ sentence, isSentenceLoading = false, children }: PageProps) {
  return (
    <div className="mx-auto flex w-full max-w-[900px] flex-col gap-5 pb-8 sm:px-6">
      <header className="flex min-w-0 flex-col gap-1">
        <Text variant="h4" as="h1">
          Spend
        </Text>
        {sentence ? (
          <Text variant="body" tone="secondary" className="break-words">
            {sentence}
          </Text>
        ) : null}
        {isSentenceLoading ? (
          <Skeleton className="h-5 w-72 max-w-full" />
        ) : null}
      </header>
      {children}
    </div>
  );
}
