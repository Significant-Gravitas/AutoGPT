import { Button } from "@/components/atoms/Button/Button";
import { Text } from "@/components/atoms/Text/Text";
import { fitsButton } from "../../CustomerSetups/names";
import { FactLine } from "../../FactLine";
import { getOrganizationName, getReviewLines } from "../helpers";
import type { SetUpCustomerState } from "../useSetUpCustomer";
import { Refusal } from "./Refusal";

export function ReviewStep({ customer }: { customer: SetUpCustomerState }) {
  const { check, form } = customer;
  const name = getOrganizationName(form);

  return (
    <>
      <dl className="flex flex-col divide-y divide-separator rounded-xl border border-border-base px-4">
        {getReviewLines(
          check.checked ?? "",
          customer.account,
          customer.serverAccount,
          form,
        ).map((line) => (
          <FactLine key={line.label} {...line} />
        ))}
      </dl>
      <Text variant="small" tone="secondary">
        AutoGPT sends the buyer nothing about the plan. You get a message to
        send.
      </Text>
      <Refusal>{customer.error}</Refusal>
      <div className="flex flex-wrap gap-2">
        <Button
          type="button"
          size="small"
          loading={customer.isSending}
          disabled={!customer.isBuyerSettled || !customer.canReview}
          onClick={customer.save}
        >
          {name && fitsButton(name) ? `Set up ${name}` : "Set up this customer"}
        </Button>
        <Button
          type="button"
          variant="ghost"
          size="small"
          disabled={customer.isSending}
          onClick={() => customer.goTo("plan")}
        >
          Back
        </Button>
      </div>
    </>
  );
}
