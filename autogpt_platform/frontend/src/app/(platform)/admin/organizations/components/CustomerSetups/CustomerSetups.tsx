"use client";

import type { CustomerSetupResult } from "@/app/api/__generated__/models/customerSetupResult";
import { Button } from "@/components/atoms/Button/Button";
import { Input } from "@/components/atoms/Input/Input";
import { Alert, AlertDescription } from "@/components/molecules/Alert/Alert";
import type { FormEvent } from "react";
import { SetupQuestion } from "../SetupFixes/components/SetupQuestion";
import { CustomerSetupFields } from "./components/CustomerSetupFields/CustomerSetupFields";
import { useCustomerSetups } from "./useCustomerSetups";

interface Props {
  onSaved: (result: CustomerSetupResult) => void;
}

export function CustomerSetups({ onSaved }: Props) {
  const customer = useCustomerSetups(onSaved);

  function handleSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    customer.save();
  }

  return (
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
        disabled={customer.isSaving}
        onChange={(event) => customer.setEmail(event.target.value)}
        wrapperClassName="!mb-0"
      />
      <CustomerSetupFields
        idPrefix="customer-setup"
        form={customer.form}
        onChange={customer.update}
        disabled={customer.isSaving}
      />
      {customer.error ? (
        <Alert variant="error">
          <AlertDescription>{customer.error}</AlertDescription>
        </Alert>
      ) : null}
      {customer.choice ? (
        <SetupQuestion
          email={customer.email.trim()}
          choice={customer.choice}
          isSending={customer.isSaving}
          onAnswer={customer.answer}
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
  );
}
