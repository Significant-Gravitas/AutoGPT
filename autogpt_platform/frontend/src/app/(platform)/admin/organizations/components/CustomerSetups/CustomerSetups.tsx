"use client";

import { Button } from "@/components/atoms/Button/Button";
import { Input } from "@/components/atoms/Input/Input";
import { Text } from "@/components/atoms/Text/Text";
import { Alert, AlertDescription } from "@/components/molecules/Alert/Alert";
import type { FormEvent } from "react";
import { PaginationControls } from "@/components/molecules/PaginationControls/PaginationControls";
import { CustomerSetupFields } from "./components/CustomerSetupFields/CustomerSetupFields";
import { SetupChoiceNotice } from "./components/SetupChoiceNotice";
import { WaitingSetups } from "./components/WaitingSetups";
import { useCustomerSetups } from "./useCustomerSetups";

export function CustomerSetups() {
  const customer = useCustomerSetups();

  function handleSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    void customer.save();
  }

  return (
    <div className="flex flex-col gap-6">
      <form onSubmit={handleSubmit} className="flex flex-col gap-3">
        <Input
          id="customer-setup-email"
          label="Customer email"
          type="email"
          size="small"
          autoComplete="off"
          spellCheck={false}
          placeholder="name@company.com"
          value={customer.email}
          onChange={(event) => customer.setEmail(event.target.value)}
          wrapperClassName="!mb-0"
        />
        <CustomerSetupFields
          idPrefix="customer-setup"
          form={customer.form}
          onChange={customer.update}
        />
        {customer.error ? (
          <Alert variant="error">
            <AlertDescription>{customer.error}</AlertDescription>
          </Alert>
        ) : null}
        {customer.choice ? (
          <SetupChoiceNotice
            choice={customer.choice}
            isSaving={customer.isSaving}
            onConfirmAccount={customer.confirmAccount}
            onUse={customer.saveFor}
            onCreate={customer.saveAnother}
          />
        ) : null}
        <Button
          type="submit"
          variant="primary"
          size="small"
          loading={customer.isSaving}
          disabled={!customer.canSave}
          className="w-full sm:w-auto sm:self-end"
        >
          Set up customer
        </Button>
      </form>
      <div className="flex flex-col gap-3">
        <Text variant="body" weight="medium" as="h3">
          Waiting for the customer
        </Text>
        <WaitingSetups
          setups={customer.setups}
          isLoading={customer.isLoading}
          isError={customer.isError}
          onRetry={customer.retry}
        />
        {customer.pages > 1 ? (
          <PaginationControls
            currentPage={customer.page}
            totalPages={customer.pages}
            onPageChange={customer.setPage}
          />
        ) : null}
      </div>
    </div>
  );
}
