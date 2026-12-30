"use client";

import type { ExistingAccount } from "@/app/api/__generated__/models/existingAccount";
import { Button } from "@/components/atoms/Button/Button";
import { Icon } from "@/components/atoms/Icon/Icon";
import { Text } from "@/components/atoms/Text/Text";
import { Alert, AlertDescription } from "@/components/molecules/Alert/Alert";
import { Mail01Icon } from "@hugeicons/core-free-icons";
import { useRef } from "react";
import { AccountCard, getCheckedFacts } from "./AccountCard";
import { AccountQuestion } from "./AccountQuestion";
import { AddressField, CheckFailed } from "./AddressField";
import type { AddressCheckState } from "./useAddressCheck";

interface Props {
  id: string;
  label: string;
  check: AddressCheckState;
  disabled?: boolean;
  /** What the server said of the account, when it asked back about it. */
  serverAccount?: ExistingAccount | null;
  /** After the check itself keeps that it is theirs. */
  onConfirm?: () => void;
  /** Opens the setup that waits for the address already. */
  onShowWaiting?: (setupID: string) => void;
}

export function AddressCheck({
  id,
  label,
  check,
  disabled = false,
  serverAccount,
  onConfirm,
  onShowWaiting,
}: Props) {
  const inputRef = useRef<HTMLInputElement>(null);
  const { waiting } = check;

  function changeAddress() {
    inputRef.current?.focus();
    inputRef.current?.select();
  }

  return (
    <div className="flex flex-col gap-3">
      <AddressField
        ref={inputRef}
        id={id}
        label={label}
        check={check}
        disabled={disabled}
      />
      <div aria-live="polite" className="flex flex-col gap-3">
        {check.isFailed ? (
          <CheckFailed onRetry={check.check} disabled={disabled} />
        ) : null}
        {check.isKnown && !check.account ? (
          <NoAccount address={check.checked ?? ""} />
        ) : null}
        {check.isKnown && check.account ? (
          <AccountCard
            email={check.account.user.email}
            image={check.account.user.image}
            isBanned={check.account.user.banned}
            facts={getCheckedFacts(check.account, serverAccount)}
          />
        ) : null}
        {waiting ? (
          <Alert variant="error">
            <AlertDescription>
              {
                "A setup for this address is already waiting. Change that one instead. "
              }
              {onShowWaiting ? (
                <Button
                  type="button"
                  variant="link"
                  size="inline"
                  onClick={() => onShowWaiting(waiting.id)}
                >
                  Show that setup
                </Button>
              ) : null}
            </AlertDescription>
          </Alert>
        ) : null}
        {check.isKnown && check.account && !waiting && !check.isConfirmed ? (
          <AccountQuestion
            disabled={disabled}
            onConfirm={() => {
              check.confirm();
              onConfirm?.();
            }}
            onChangeAddress={changeAddress}
          />
        ) : null}
      </div>
    </div>
  );
}

function NoAccount({ address }: { address: string }) {
  return (
    <div className="flex items-start gap-3 rounded-xl border border-border-base px-4 py-3">
      <span
        aria-hidden="true"
        className="flex size-10 shrink-0 items-center justify-center rounded-full border border-dashed border-border-strong"
      >
        <Icon icon={Mail01Icon} size={18} tone="muted" />
      </span>
      <div className="flex min-w-0 flex-1 flex-col gap-0.5">
        <Text variant="body" weight="medium" className="break-words">
          {`No account uses ${address} yet`}
        </Text>
        <Text variant="body" tone="secondary">
          The setup waits for exactly this address. Check the spelling.
        </Text>
      </div>
    </div>
  );
}
