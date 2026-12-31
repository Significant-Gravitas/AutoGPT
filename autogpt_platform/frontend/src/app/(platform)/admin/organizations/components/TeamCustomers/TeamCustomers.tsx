"use client";

import { Button } from "@/components/atoms/Button/Button";
import { Text } from "@/components/atoms/Text/Text";
import { PlusSignIcon } from "@hugeicons/core-free-icons";
import { AdminSection } from "../../../components/AdminSection";
import { AccessGrantList } from "../AccessGrantList/AccessGrantList";
import { useAccessGrants } from "../AccessGrantList/useAccessGrants";
import { CustomerList } from "../CustomerList/CustomerList";
import { CustomerPanel, PAGE_HEADER_ID } from "../CustomerPanel";
import { CustomerSetups } from "../CustomerSetups/CustomerSetups";
import { EnableAccessForm } from "../EnableAccessForm/EnableAccessForm";
import { SetupDialog } from "../SetupDialog";
import { SetupRecord } from "../SetupRecord/SetupRecord";
import { TeamPlans } from "../TeamPlans/TeamPlans";
import { useTeamCustomers } from "./useTeamCustomers";

export function TeamCustomers() {
  const customers = useTeamCustomers();
  const access = useAccessGrants();
  const { openSetup, dialog } = customers;

  return (
    <div className="flex w-full max-w-[1120px] flex-col gap-6">
      <header
        id={PAGE_HEADER_ID}
        tabIndex={-1}
        className="flex flex-col gap-3 focus:outline-none md:flex-row md:items-start md:justify-between md:gap-6"
      >
        <div className="flex min-w-0 flex-col gap-1">
          <Text variant="h4" as="h1">
            Team customers
          </Text>
          <Text variant="body" tone="secondary">
            Set up a company that bought a team plan, or see who is still
            waiting.
          </Text>
        </div>
        <Button
          size="small"
          leadingIcon={PlusSignIcon}
          onClick={customers.setUp}
          className="shrink-0"
        >
          Set up a customer
        </Button>
      </header>
      <CustomerList
        setups={customers.setups}
        isError={customers.isError}
        onRetry={customers.retry}
        tab={customers.tab}
        onTabChange={customers.setTab}
        onOpen={customers.open}
        onFix={customers.fix}
        onSetUp={customers.setUp}
      />
      <AdminSection
        title="Turn organizations on"
        description="Access only, with no plan. Find the account by the email it signs in with."
      >
        <EnableAccessForm
          isEnabling={access.isEnabling}
          onEnable={access.enable}
        />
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
          grants={access.grants}
          total={access.total}
          isLoading={access.isLoading}
          isError={access.isError}
          onRetry={access.retry}
          search={access.search}
          onSearchChange={access.changeSearch}
          page={access.page}
          onPageChange={access.setPage}
          isDisabling={access.isDisabling}
          onDisable={access.disable}
        />
      </AdminSection>
      {customers.isSettingUp ? (
        <CustomerPanel
          title="Set up a customer"
          isWide
          onClose={customers.closePanel}
        >
          <CustomerSetups onSaved={customers.handleSaved} />
        </CustomerPanel>
      ) : null}
      {openSetup ? (
        <SetupRecord
          setup={openSetup}
          onFix={(kind) => customers.fix(openSetup, kind)}
          onAction={(job) => customers.act(openSetup, job)}
          onClose={customers.closePanel}
        />
      ) : null}
      {dialog ? (
        <SetupDialog
          setup={dialog.setup}
          job={dialog.job}
          onClose={customers.closeDialog}
        />
      ) : null}
    </div>
  );
}
