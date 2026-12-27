"use client";

import { Text } from "@/components/atoms/Text/Text";
import { AdminSection } from "../../../components/AdminSection";
import { AccessGrantList } from "../AccessGrantList/AccessGrantList";
import { CustomerSetups } from "../CustomerSetups/CustomerSetups";
import { EnableAccessForm } from "../EnableAccessForm/EnableAccessForm";
import { TeamPlans } from "../TeamPlans/TeamPlans";
import { useOrgAccessView } from "./useOrgAccessView";

export function OrgAccessView() {
  const view = useOrgAccessView();

  return (
    <div className="flex w-full max-w-[1120px] flex-col gap-6">
      <div className="flex flex-col gap-1">
        <Text variant="h4" as="h1">
          Organization access
        </Text>
        <Text variant="body" tone="secondary">
          Organizations stay hidden for every account until you turn them on
          here. Each team organization such an account creates passes access on
          to its members and to the people it invites, whoever owns it later.
        </Text>
      </div>
      <AdminSection
        title="Set up a customer"
        description="Give a buyer organizations, a plan, seats and credits in one step, before or after they sign up. Their organization starts with all of it."
      >
        <CustomerSetups />
      </AdminSection>
      <AdminSection
        title="Turn organizations on"
        description="Access only, with no plan. Find the account by the email it signs in with."
      >
        <EnableAccessForm isEnabling={view.isEnabling} onEnable={view.enable} />
      </AdminSection>
      <AdminSection
        title="Team plans"
        description="Find an account by the email it signs in with, then turn each of its team organizations on or off, set its plan and add the credits an invoice paid for."
      >
        <TeamPlans />
      </AdminSection>
      <AdminSection
        title="Accounts with organizations"
        description="Accounts you turned organizations on for, newest first."
      >
        <AccessGrantList
          grants={view.grants}
          total={view.total}
          isLoading={view.isLoading}
          isError={view.isError}
          onRetry={view.retry}
          search={view.search}
          onSearchChange={view.changeSearch}
          page={view.page}
          onPageChange={view.setPage}
          isDisabling={view.isDisabling}
          onDisable={view.disable}
        />
      </AdminSection>
    </div>
  );
}
