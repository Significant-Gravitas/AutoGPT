"use client";

import { Button } from "@/components/atoms/Button/Button";
import { Input } from "@/components/atoms/Input/Input";
import { Text } from "@/components/atoms/Text/Text";
import { isKey } from "@/lib/keyboard";
import type { KeyboardEvent, Ref } from "react";
import type { AddressCheckState } from "./useAddressCheck";

interface Props {
  ref?: Ref<HTMLInputElement>;
  id: string;
  label: string;
  check: AddressCheckState;
  disabled?: boolean;
}

export function AddressField({ ref, id, label, check, disabled }: Props) {
  // Enter checks the address; it doesn't send the form around it.
  function handleKeyDown(event: KeyboardEvent) {
    if (!isKey(event, "Enter")) return;
    event.preventDefault();
    if (!check.isChecking) check.check();
  }

  return (
    <div className="flex items-end gap-2">
      <Input
        ref={ref}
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
        // The field keeps 2px under itself.
        className="mb-0.5 shrink-0"
      >
        Check
      </Button>
    </div>
  );
}

interface CheckFailedProps {
  children: string;
  /** Left out where trying again can't help. */
  onRetry?: () => void;
  disabled?: boolean;
}

export function CheckFailed({ children, onRetry, disabled }: CheckFailedProps) {
  return (
    <div className="flex items-center justify-between gap-3 rounded-xl border border-border-base px-4 py-3">
      <Text variant="body" tone="secondary">
        {children}
      </Text>
      {onRetry ? (
        <Button
          type="button"
          variant="secondary"
          size="small"
          disabled={disabled}
          onClick={onRetry}
          className="shrink-0"
        >
          Try again
        </Button>
      ) : null}
    </div>
  );
}
