import { Button } from "@/components/atoms/Button/Button";
import { AccountCard, getServerFacts } from "../../AddressCheck/AccountCard";
import { AccountQuestion } from "../../AddressCheck/AccountQuestion";
import { AddressCheck } from "../../AddressCheck/AddressCheck";
import { AddressField } from "../../AddressCheck/AddressField";
import type { SetUpCustomerState } from "../useSetUpCustomer";
import { Refusal } from "./Refusal";

const FIELD_ID = "set-up-buyer";

interface Props {
  customer: SetUpCustomerState;
  onShowSetup: (setupID: string) => void;
}

export function BuyerStep({ customer, onShowSetup }: Props) {
  const { check } = customer;
  const { serverAccount } = customer;
  const isAsking = check.account !== null && !check.isConfirmed;

  function changeAddress() {
    document.getElementById(FIELD_ID)?.focus();
  }

  if (serverAccount) {
    return (
      <>
        <AddressField id={FIELD_ID} label="Buyer's email" check={check} />
        <AccountCard
          email={check.checked ?? ""}
          facts={getServerFacts(serverAccount)}
        />
        {customer.isBuyerSettled ? (
          <Continue onContinue={() => customer.goTo("plan")} />
        ) : (
          <AccountQuestion
            onConfirm={customer.confirmServerAccount}
            onChangeAddress={changeAddress}
          />
        )}
      </>
    );
  }

  return (
    <>
      <AddressCheck
        id={FIELD_ID}
        label="Buyer's email"
        check={check}
        onConfirm={() => customer.goTo("plan")}
        onShowWaiting={onShowSetup}
      />
      {check.waiting ? null : <Refusal>{customer.error}</Refusal>}
      {check.isKnown && (!isAsking || check.waiting) ? (
        <Continue
          isOff={!check.isSettled}
          onContinue={() => customer.goTo("plan")}
        />
      ) : null}
    </>
  );
}

interface ContinueProps {
  isOff?: boolean;
  onContinue: () => void;
}

function Continue({ isOff = false, onContinue }: ContinueProps) {
  return (
    <div className="flex">
      <Button type="button" size="small" disabled={isOff} onClick={onContinue}>
        Continue
      </Button>
    </div>
  );
}
