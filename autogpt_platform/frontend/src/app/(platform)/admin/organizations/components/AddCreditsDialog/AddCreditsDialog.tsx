"use client";

import type { OrgPlanSummary } from "@/app/api/__generated__/models/orgPlanSummary";
import { Input } from "@/components/atoms/Input/Input";
import { Text } from "@/components/atoms/Text/Text";
import { Alert, AlertDescription } from "@/components/molecules/Alert/Alert";
import {
  formatCreditCount,
  formatDollars,
  INVOICE_MAX_LENGTH,
} from "../../dollars";
import { fitsButton, nameInTitle } from "../CustomerSetups/names";
import { StaffDialog } from "../StaffDialog";
import { useAddCredits } from "./useAddCredits";

interface Props {
  org: OrgPlanSummary;
  onClose: () => void;
}

export function AddCreditsDialog({ org, onClose }: Props) {
  const adding = useAddCredits({ org, onClose });
  const { credits } = adding;
  const isHeld = adding.isSending || adding.isUnknown;

  function getActionLabel() {
    if (adding.isUnknown) return "Try again";
    if (credits === null) return "Add credits";
    const amount = formatDollars(credits);
    return fitsButton(org.name)
      ? `Add ${amount} to ${org.name}`
      : `Add ${amount}`;
  }

  return (
    <StaffDialog
      title={`Add credits to ${nameInTitle(org.name)}`}
      maxWidth="32rem"
      error={adding.error}
      keepLabel={adding.isUnknown ? "Close" : "Cancel"}
      actionLabel={getActionLabel()}
      isOff={!adding.canAdd}
      isSending={adding.isSending}
      onAction={adding.add}
      onClose={onClose}
    >
      <div className="grid items-start gap-3 md:grid-cols-2 md:gap-5">
        <Input
          id="add-credits-dollars"
          label="Credits ($)"
          labelVariant="body"
          type="amount"
          amountPrefix="$"
          decimalCount={2}
          size="small"
          textSize="body-lg"
          hint={
            credits === null ? undefined : `= ${formatCreditCount(credits)}`
          }
          placeholder="$500"
          value={adding.dollars}
          disabled={isHeld}
          onChange={(event) => adding.changeDollars(event.target.value)}
          wrapperClassName="!mb-0"
        />
        <Input
          id="add-credits-invoice"
          label="Invoice"
          labelVariant="body"
          size="small"
          textSize="body-lg"
          autoComplete="off"
          spellCheck={false}
          maxLength={INVOICE_MAX_LENGTH}
          hint="Adds its credits once"
          placeholder="INV-1050"
          value={adding.invoice}
          disabled={isHeld}
          onChange={(event) => adding.changeInvoice(event.target.value)}
          wrapperClassName="!mb-0"
        />
      </div>
      {adding.dollars && credits === null ? (
        <Text variant="small" weight="medium" tone="error">
          Enter from $0.01 to $1,000,000.00.
        </Text>
      ) : null}
      <dl className="flex flex-col divide-y divide-separator rounded-xl border border-border-base px-4">
        <Sum label={`${org.name} has now`} value={formatDollars(org.balance)} />
        {/* The balance may have them already when no answer came. */}
        {adding.notice || adding.isUnknown ? null : (
          <>
            <Sum label="You add" value={formatDollars(credits ?? 0)} />
            <Sum
              label={`${org.name} will have`}
              value={formatDollars(org.balance + (credits ?? 0))}
            />
          </>
        )}
      </dl>
      <Text variant="small" tone="muted">
        {"Credits can't be taken back here."}
      </Text>
      {adding.notice ? (
        <Alert>
          <AlertDescription className="break-words">
            {adding.notice}
          </AlertDescription>
        </Alert>
      ) : null}
    </StaffDialog>
  );
}

function Sum({ label, value }: { label: string; value: string }) {
  return (
    <div className="flex items-baseline justify-between gap-4 py-2.5">
      <Text variant="body" as="dt" tone="muted" className="break-words">
        {label}
      </Text>
      <Text variant="body" as="dd" weight="medium" tabular>
        {value}
      </Text>
    </div>
  );
}
