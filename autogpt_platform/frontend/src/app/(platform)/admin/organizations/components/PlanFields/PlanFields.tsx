"use client";

import { SubscriptionTier } from "@/app/api/__generated__/models/subscriptionTier";
import { Button } from "@/components/atoms/Button/Button";
import { Checkbox } from "@/components/atoms/Checkbox/Checkbox";
import { Input } from "@/components/atoms/Input/Input";
import { Select } from "@/components/atoms/Select/Select";
import { Text } from "@/components/atoms/Text/Text";
import { CompanyAboutField } from "@/components/contextual/CompanyAboutField/CompanyAboutField";
import { cn } from "@/lib/utils";
import { type ReactNode, useState } from "react";
import { describeDaysAhead } from "../../dates";
import { formatCreditCount, parseDollars } from "../../dollars";
import { getEnd, getProblems, type SetupForm } from "../CustomerSetups/form";
import { REFERENCE_MAX_LENGTH } from "../TeamPlans/components/AddCreditsDialog/helpers";
import {
  MAX_SEATS,
  NOTE_MAX_LENGTH,
  TIER_OPTIONS,
  toTier,
} from "../TeamPlans/components/SetPlanDialog/helpers";

interface Props {
  idPrefix: string;
  form: SetupForm;
  onChange: (patch: Partial<SetupForm>) => void;
  /** The organization's field, or the choice among theirs. */
  organization: ReactNode;
  /** The server's sentence about one of them, shown under it. */
  refusal?: { field: "invoice" | "last-day"; message: string } | null;
  /** Two fields side by side where a dialog has the room. A phone's dialog
   * drops the hints. */
  isInDialog?: boolean;
  disabled?: boolean;
}

export function PlanFields({
  idPrefix,
  form,
  onChange,
  organization,
  refusal,
  isInDialog = false,
  disabled = false,
}: Props) {
  const [isLastDayLeft, setIsLastDayLeft] = useState(false);
  const [hasNote, setHasNote] = useState(form.note !== "");
  const problems = getProblems(form);
  // A day that is only missing is no mistake until staff move past it.
  const lastDayError =
    (form.lastDay || isLastDayLeft ? problems.lastDay : undefined) ??
    getRefusal("last-day");
  const invoiceError = problems.invoice ?? getRefusal("invoice");
  const endsAt = getEnd(form);
  const credits = parseDollars(form.dollars);
  const wide = isInDialog ? "col-span-2 md:col-span-1" : "col-span-2";

  function getRefusal(field: "invoice" | "last-day") {
    return refusal?.field === field ? refusal.message : undefined;
  }

  function hint(text: string) {
    return isInDialog ? <span className="max-md:hidden">{text}</span> : text;
  }

  // The sentence under a field takes no room of its own, so each field with one
  // leaves it.
  return (
    <fieldset
      disabled={disabled}
      className="grid min-w-0 grid-cols-2 items-start gap-3"
    >
      <div className="col-span-2">{organization}</div>
      <div className="col-span-2 flex flex-col gap-1">
        <CompanyAboutField
          id={`${idPrefix}-about`}
          label="About the company"
          labelVariant="body"
          placeholder="What they do, who their customers are, the tools they use"
          note="Optional. The customer reads this and can change it. Otto and their experts read it in every chat there."
          size="small"
          value={form.about}
          onChange={(about) => onChange({ about })}
        />
        {problems.about ? (
          <Text variant="small" weight="medium" tone="error">
            {problems.about}
          </Text>
        ) : null}
      </div>
      <div className="flex flex-col gap-1">
        <Select
          id={`${idPrefix}-tier`}
          label="Tier"
          labelVariant="body"
          placeholder="Choose a tier"
          size="small"
          value={form.tier}
          onValueChange={(value) => onChange({ tier: toTier(value) })}
          options={TIER_OPTIONS}
          disabled={disabled}
          wrapperClassName="!mb-0"
        />
        {form.tier === SubscriptionTier.BUSINESS ? (
          <Text
            variant="small"
            tone="muted"
            className={isInDialog ? "max-md:hidden" : undefined}
          >
            Buyers see this as Team plan
          </Text>
        ) : null}
      </div>
      <div className={problems.seats ? "pb-10" : undefined}>
        <Input
          id={`${idPrefix}-seats`}
          label="Seats"
          labelVariant="body"
          type="number"
          size="small"
          textSize="body-lg"
          min={1}
          max={MAX_SEATS}
          step={1}
          placeholder="15"
          value={form.seats}
          onChange={(event) => onChange({ seats: event.target.value })}
          error={problems.seats}
          wrapperClassName="!mb-0"
        />
      </div>
      <div className={cn(wide, lastDayError && "pb-6")}>
        <Input
          id={`${idPrefix}-last-day`}
          label="Last day"
          labelVariant="body"
          type="date"
          size="small"
          textSize="body-lg"
          hint={
            endsAt && !form.hasNoLastDay && !problems.lastDay
              ? hint(describeDaysAhead(endsAt))
              : undefined
          }
          value={form.lastDay}
          disabled={form.hasNoLastDay}
          onBlur={() => setIsLastDayLeft(true)}
          onChange={(event) => onChange({ lastDay: event.target.value })}
          error={lastDayError}
          wrapperClassName="!mb-0"
        />
      </div>
      <label
        className={cn(
          "flex items-center gap-2",
          wide,
          isInDialog && "md:pt-10",
        )}
      >
        <Checkbox
          checked={form.hasNoLastDay}
          disabled={disabled}
          onCheckedChange={(checked) =>
            onChange(
              checked === true
                ? { hasNoLastDay: true, lastDay: "" }
                : { hasNoLastDay: false },
            )
          }
        />
        <Text variant="body" as="span" tone="secondary">
          No last day
        </Text>
      </label>
      <div className={cn(wide, problems.dollars && "pb-10")}>
        <Input
          id={`${idPrefix}-credits`}
          label="Credits ($)"
          labelVariant="body"
          type="amount"
          amountPrefix="$"
          decimalCount={2}
          size="small"
          textSize="body-lg"
          hint={
            credits === null
              ? undefined
              : hint(`= ${formatCreditCount(credits)}`)
          }
          placeholder="$2,500"
          value={form.dollars}
          onChange={(event) => onChange({ dollars: event.target.value })}
          error={problems.dollars}
          wrapperClassName="!mb-0"
        />
      </div>
      <div className={cn(wide, invoiceError && (refusal ? "pb-12" : "pb-6"))}>
        <Input
          id={`${idPrefix}-invoice`}
          label="Invoice"
          labelVariant="body"
          size="small"
          textSize="body-lg"
          autoComplete="off"
          spellCheck={false}
          maxLength={REFERENCE_MAX_LENGTH}
          hint={hint("Adds its credits once")}
          placeholder="INV-1042"
          value={form.invoice}
          onChange={(event) => onChange({ invoice: event.target.value })}
          error={invoiceError}
          wrapperClassName="!mb-0"
        />
      </div>
      <div className="col-span-2">
        {hasNote ? (
          <Input
            id={`${idPrefix}-note`}
            label="Note"
            labelVariant="body"
            size="small"
            textSize="body-lg"
            hint={hint("Staff only. No names or email addresses.")}
            maxLength={NOTE_MAX_LENGTH}
            placeholder="Annual plan"
            value={form.note}
            onChange={(event) => onChange({ note: event.target.value })}
            wrapperClassName="!mb-0"
          />
        ) : (
          <Button
            type="button"
            variant="link"
            size="inline"
            onClick={() => setHasNote(true)}
          >
            Add a note
          </Button>
        )}
      </div>
    </fieldset>
  );
}
