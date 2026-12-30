"use client";

import { Button } from "@/components/atoms/Button/Button";
import { Text } from "@/components/atoms/Text/Text";
import { PlusSignIcon } from "@hugeicons/core-free-icons";
import { AdminSection } from "../../../components/AdminSection";
import { AccessGrantList } from "../AccessGrantList/AccessGrantList";
import { useAccessGrants } from "../AccessGrantList/useAccessGrants";
import { CustomerList } from "../CustomerList/CustomerList";
import { CustomerRecord } from "../CustomerRecord/CustomerRecord";
import { PAGE_HEADER_ID } from "../CustomerPanel";
import { EnableAccessForm } from "../EnableAccessForm/EnableAccessForm";
import { FindCustomer } from "../FindCustomer/FindCustomer";
import { Receipt } from "../Receipt/Receipt";
import { SetupDialog } from "../SetupDialog";
import { SetUpCustomer } from "../SetUpCustomer/SetUpCustomer";
import { SetupRecord } from "../SetupRecord/SetupRecord";
import { useTeamCustomers } from "./useTeamCustomers";

export function TeamCustomers() {
  const customers = useTeamCustomers();
  const access = useAccessGrants();
  const { shownSetup, customer, dialog } = customers;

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
          onClick={() => customers.setUp()}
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
        onOpen={(setup) => customers.show(setup.id)}
        newSetupID={customers.receipt?.result.pending?.id}
        onFix={customers.fix}
        onSetUp={() => customers.setUp()}
      />
      <FindCustomer onOpen={customers.openCustomer} />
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
      {customers.settingUp ? (
        <SetUpCustomer
          initialEmail={customers.settingUp.email}
          setups={customers.setups ?? []}
          onSaved={customers.showReceipt}
          onShowSetup={customers.show}
          onClose={customers.closePanel}
        />
      ) : null}
      {customers.receipt ? (
        <Receipt
          saved={customers.receipt}
          setup={shownSetup}
          onChange={(setup) => customers.act(setup, "change")}
          onCancel={(setup) => customers.act(setup, "cancel")}
          onOpen={customers.openCustomer}
          onClose={customers.closePanel}
        />
      ) : null}
      {customers.isRecordOpen && shownSetup ? (
        <SetupRecord
          setup={shownSetup}
          onFix={(kind) => customers.fix(shownSetup, kind)}
          onAction={(job) => customers.act(shownSetup, job)}
          onClose={customers.closePanel}
        />
      ) : null}
      {customer ? (
        <CustomerRecord
          key={customer.org.org_id}
          orgID={customer.org.org_id}
          name={customer.org.name}
          initialJob={customer.job}
          invoice={customer.invoice}
          setups={customers.setups}
          onSetUp={customers.setUp}
          onClose={customers.closePanel}
        />
      ) : null}
      {dialog ? (
        <SetupDialog
          setup={dialog.setup}
          job={dialog.job}
          setups={customers.setups ?? []}
          onSaved={customers.handleDialogSaved}
          onMoved={customers.handleMoved}
          onCanceled={customers.handleCanceled}
          onShowSetup={customers.showInstead}
          onClose={customers.closeDialog}
        />
      ) : null}
    </div>
  );
}
