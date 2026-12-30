import { Button } from "@/components/atoms/Button/Button";
import { AddressCheck } from "../../AddressCheck/AddressCheck";
import type { SetUpCustomerState } from "../useSetUpCustomer";
import { Refusal } from "./Refusal";

interface Props {
  customer: SetUpCustomerState;
  onShowSetup: (setupID: string) => void;
}

export function BuyerStep({ customer, onShowSetup }: Props) {
  const { check } = customer;
  const isAsking = check.account !== null && !check.isConfirmed;

  return (
    <>
      <AddressCheck
        id="set-up-buyer"
        label="Buyer's email"
        check={check}
        serverAccount={customer.serverAccount}
        onConfirm={() => customer.goTo("plan")}
        onShowWaiting={onShowSetup}
      />
      {check.waiting ? null : <Refusal>{customer.error}</Refusal>}
      {check.isKnown && (!isAsking || check.waiting) ? (
        <div className="flex">
          <Button
            type="button"
            size="small"
            disabled={!check.isSettled}
            onClick={() => customer.goTo("plan")}
          >
            Continue
          </Button>
        </div>
      ) : null}
    </>
  );
}
