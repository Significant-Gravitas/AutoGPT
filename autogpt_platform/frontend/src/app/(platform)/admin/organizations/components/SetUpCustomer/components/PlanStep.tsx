"use client";

import { Button } from "@/components/atoms/Button/Button";
import { Text } from "@/components/atoms/Text/Text";
import { type FormEvent, useEffect } from "react";
import { getOwned } from "../../AddressCheck/checkAddress";
import { OrganizationField } from "../../PlanFields/OrganizationField";
import { PlanFields } from "../../PlanFields/PlanFields";
import { DestinationPicker } from "../../SetupFixes/components/DestinationPicker";
import { describeNewOne } from "../../SetupFixes/newOne";
import { describeTheirs } from "../helpers";
import type { SetUpCustomerState } from "../useSetUpCustomer";
import { Refusal } from "./Refusal";

const ID_PREFIX = "set-up";

export function PlanStep({ customer }: { customer: SetUpCustomerState }) {
  const { form, theirs, focus } = customer;
  const { account } = customer.check;
  const owned = account ? getOwned(account).length : undefined;

  // A refusal opens the step at the field it is about.
  useEffect(() => {
    if (focus) document.getElementById(`${ID_PREFIX}-${focus}`)?.focus();
  }, [focus]);

  function handleSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (customer.canReview) customer.goTo("review");
  }

  return (
    <form onSubmit={handleSubmit} className="flex flex-col gap-3">
      <PlanFields
        idPrefix={ID_PREFIX}
        form={form}
        onChange={customer.update}
        organization={
          theirs.length > 0 ? (
            <div className="flex flex-col gap-2">
              <div className="flex flex-col">
                <Text variant="body" weight="medium">
                  Which organization?
                </Text>
                <Text variant="small" tone="muted">
                  {describeTheirs(theirs)}
                </Text>
              </div>
              <DestinationPicker
                organizations={theirs}
                value={customer.destination}
                onChange={customer.choose}
                newNote={describeNewOne(owned)}
              />
            </div>
          ) : (
            <OrganizationField
              idPrefix={ID_PREFIX}
              form={form}
              onChange={customer.update}
            />
          )
        }
      />
      <Refusal>{customer.error}</Refusal>
      <div className="flex">
        <Button type="submit" size="small" disabled={!customer.canReview}>
          Review
        </Button>
      </div>
    </form>
  );
}
