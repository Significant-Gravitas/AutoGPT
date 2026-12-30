"use client";

import type { ExistingAccount } from "@/app/api/__generated__/models/existingAccount";
import { Button } from "@/components/atoms/Button/Button";
import { Icon } from "@/components/atoms/Icon/Icon";
import { Input } from "@/components/atoms/Input/Input";
import { Text } from "@/components/atoms/Text/Text";
import { Alert, AlertDescription } from "@/components/molecules/Alert/Alert";
import { isKey } from "@/lib/keyboard";
import { Mail01Icon } from "@hugeicons/core-free-icons";
import { type KeyboardEvent, useRef } from "react";
import { AccountCard, getCheckedFacts } from "./AccountCard";
import { AccountQuestion } from "./AccountQuestion";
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

  // Enter checks the address; it doesn't send the form around it.
  function handleKeyDown(event: KeyboardEvent) {
    if (!isKey(event, "Enter")) return;
    event.preventDefault();
    if (!check.isChecking) check.check();
  }

  function changeAddress() {
    inputRef.current?.focus();
    inputRef.current?.select();
  }

  return (
    <div className="flex flex-col gap-3">
      <div className="flex items-end gap-2">
        <Input
          ref={inputRef}
          id={id}
          label={label}
          labelVariant="body"
          type="email"
          size="small"
          textSize="body-lg"
          autoComplete="off"
          spellCheck={false}
          placeholder="name@company.com"
          value={check.address}
          disabled={disabled}
          onChange={(event) => check.change(event.target.value)}
          onKeyDown={handleKeyDown}
          wrapperClassName="!mb-0"
        />
        <Button
          type="button"
          variant="secondary"
          size="small"
          loading={check.isChecking}
          disabled={disabled || !check.address.trim()}
          onClick={check.check}
          className="shrink-0"
        >
          Check
        </Button>
      </div>
      <div aria-live="polite" className="flex flex-col gap-3">
        {check.isFailed ? (
          <div className="flex items-center justify-between gap-3 rounded-xl border border-border-base px-4 py-3">
            <Text variant="body" tone="secondary">
              {"Couldn't check this address."}
            </Text>
            <Button
              type="button"
              variant="secondary"
              size="small"
              disabled={disabled}
              onClick={check.check}
              className="shrink-0"
            >
              Try again
            </Button>
          </div>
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
