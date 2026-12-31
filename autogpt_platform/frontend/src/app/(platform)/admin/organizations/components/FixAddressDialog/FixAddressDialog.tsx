"use client";

import type { PendingCustomerSetup } from "@/app/api/__generated__/models/pendingCustomerSetup";
import { Text } from "@/components/atoms/Text/Text";
import { StaffDialog } from "../StaffDialog";
import { MoveForm } from "./MoveForm";
import { type OnMoved, useFixAddress } from "./useFixAddress";

// A longer address would not fit the button on a phone.
const LONGEST_IN_BUTTON = 32;

interface Props {
  setup: PendingCustomerSetup;
  setups: PendingCustomerSetup[];
  onMoved: OnMoved;
  onShowSetup: (setupID: string) => void;
  /** Searches the list for an address. */
  onLookUp: (email: string) => void;
  onClose: () => void;
}

export function FixAddressDialog({
  setup,
  setups,
  onMoved,
  onShowSetup,
  onLookUp,
  onClose,
}: Props) {
  const fix = useFixAddress({ setup, setups, onMoved });
  const { stop } = fix;

  function getActionLabel() {
    if (!stop) return fix.isTriedAlready ? "Try again" : "Move it";
    if (!stop.lookUp) return undefined;
    return stop.lookUp.length > LONGEST_IN_BUTTON
      ? "Look up this address"
      : `Look up ${stop.lookUp}`;
  }

  return (
    <StaffDialog
      title="Fix the address"
      maxWidth="32rem"
      error={fix.error}
      question={fix.question}
      keepLabel={stop || fix.isTriedAlready ? "Close" : "Keep it"}
      actionLabel={getActionLabel()}
      isOff={stop ? !stop.lookUp : !fix.isReady}
      isSending={fix.isSending}
      onAction={() => {
        if (stop?.lookUp) onLookUp(stop.lookUp);
        else fix.move();
      }}
      onClose={onClose}
    >
      <Text variant="body" weight="medium" className="break-all">
        {setup.email}
      </Text>
      {stop ? (
        <Text variant="body" tone="secondary" className="break-words">
          {stop.why}
        </Text>
      ) : (
        <MoveForm setup={setup} fix={fix} onShowSetup={onShowSetup} />
      )}
    </StaffDialog>
  );
}
