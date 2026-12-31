"use client";

import { OrgPlanInputStatus } from "@/app/api/__generated__/models/orgPlanInputStatus";
import type { OrgPlanSummary } from "@/app/api/__generated__/models/orgPlanSummary";
import type { OrgPlanView } from "@/app/api/__generated__/models/orgPlanView";
import { SubscriptionTier } from "@/app/api/__generated__/models/subscriptionTier";
import { Button } from "@/components/atoms/Button/Button";
import { Checkbox } from "@/components/atoms/Checkbox/Checkbox";
import { Input } from "@/components/atoms/Input/Input";
import { Select } from "@/components/atoms/Select/Select";
import { Text } from "@/components/atoms/Text/Text";
import { Alert, AlertDescription } from "@/components/molecules/Alert/Alert";
import { useState } from "react";
import { getPlanName } from "../../../users/helpers";
import { formatLastDay, parseLastDay, toDateField } from "../../dates";
import {
  getSeatsError,
  isCanceled,
  keepPlan,
  parseSeats,
  TIER_OPTIONS,
  toTier,
} from "../../plan";
import { fitsButton, nameInTitle, possessive } from "../CustomerSetups/names";
import { NowAfterHeader, NowAfterRow } from "../NowAfter";
import { OrganizationHead } from "../OrganizationHead";
import { StaffDialog } from "../StaffDialog";
import {
  describeChanges,
  getChanges,
  type NextPlan,
  toChangedPlan,
} from "./changes";
import { describeTooFewSeats } from "./helpers";
import { useSavePlan } from "./useSavePlan";

interface Props {
  org: OrgPlanSummary;
  onCancelPlan: () => void;
  onClose: () => void;
}

export function ChangePlanDialog({ org, onCancelPlan, onClose }: Props) {
  const { plan } = org;
  const saving = useSavePlan({ org, onClose });
  const [tier, setTier] = useState<SubscriptionTier | "">(() =>
    toTier(plan?.tier ?? ""),
  );
  const [seats, setSeats] = useState(() =>
    String(plan?.seats ?? Math.max(1, org.seats_in_use)),
  );
  const [lastDay, setLastDay] = useState(() =>
    plan?.ends_at ? toDateField(plan.ends_at) : "",
  );
  const [hasNoLastDay, setHasNoLastDay] = useState(plan?.ends_at === null);
  const next = getNextPlan();
  const changes = plan && next ? getChanges(org.name, plan, next) : [];
  const [only] = changes.length === 1 ? changes : [];
  const isNameShort = nameInTitle(org.name) === org.name;
  const it = fitsButton(org.name) ? ` ${org.name}` : "";
  const tooFew = next && describeTooFewSeats(org, next.seats);
  // The warning says it already when fewer seats is all that changes.
  const summary = tooFew && only ? null : describeChanges(changes);
  const hasPassed = !!next?.endsAt && next.endsAt <= new Date();

  function getNextPlan(): NextPlan | null {
    const seatCount = parseSeats(seats);
    // The day it has already keeps its time of day.
    const endsAt =
      plan?.ends_at && toDateField(plan.ends_at) === lastDay
        ? plan.ends_at
        : parseLastDay(lastDay);
    if (!tier || seatCount === null || (!hasNoLastDay && !endsAt)) return null;
    return { tier, seats: seatCount, endsAt: hasNoLastDay ? null : endsAt };
  }

  function getKind(field: string) {
    return changes.find((change) => change.field === field)?.kind;
  }

  function save() {
    if (!next) return;
    const terms = toChangedPlan(next);
    saving.save(
      plan
        ? keepPlan(plan, {
            ...terms,
            ...(isCanceled(plan) ? { status: OrgPlanInputStatus.active } : {}),
          })
        : {
            tier: next.tier,
            seats: next.seats,
            ends_at: next.endsAt,
            status: OrgPlanInputStatus.active,
            note: null,
          },
      plan
        ? `Changed ${possessive(org.name)} plan.`
        : `${org.name} has the ${getPlanName(next.tier)} plan now.`,
    );
  }

  function getActionLabel() {
    if (only) return only.action;
    if (!plan) {
      return isNameShort ? `Set ${possessive(org.name)} plan` : "Set the plan";
    }
    return changes.length > 1
      ? `Save ${changes.length} changes${it && ` to${it}`}`
      : "Save changes";
  }

  return (
    <StaffDialog
      title={
        plan
          ? `Change ${possessive(nameInTitle(org.name))} plan`
          : `Set a plan for ${nameInTitle(org.name)}`
      }
      maxWidth="38rem"
      error={saving.error}
      keepLabel={only?.keep ?? (plan ? "Keep it" : "Cancel")}
      actionLabel={getActionLabel()}
      isOff={!next || (plan !== null && changes.length === 0)}
      isSending={saving.isSending}
      onAction={save}
      onClose={onClose}
      aside={
        plan && !isCanceled(plan) ? (
          <Button
            type="button"
            variant="ghost"
            size="small"
            tone="error-strong"
            disabled={saving.isSending}
            onClick={onCancelPlan}
          >
            Cancel this plan…
          </Button>
        ) : null
      }
    >
      <OrganizationHead org={org} />
      {plan ? null : (
        <Text variant="body" tone="secondary" className="break-words">
          {`Use this only when “Set up their plan” can't put a setup on ${org.name}, because somebody other than its owner created it. It sets the plan alone: no credits are added, and there is no message for the buyer.`}
        </Text>
      )}
      <div className="flex flex-col">
        <NowAfterHeader />
        <div className="flex flex-col divide-y divide-separator">
          {plan && isCanceled(plan) ? (
            <NowAfterRow label="Plan" now="Canceled" change="more">
              <Text variant="body" weight="medium">
                Active
              </Text>
            </NowAfterRow>
          ) : null}
          <NowAfterRow
            label="Tier"
            now={plan ? getPlanName(plan.tier) : "No plan"}
            change={getKind("tier")}
          >
            <Select
              id="change-plan-tier"
              label="Tier"
              hideLabel
              placeholder="Choose a tier"
              size="small"
              value={tier}
              onValueChange={(value) => {
                setTier(toTier(value));
                saving.clearError();
              }}
              options={TIER_OPTIONS}
              disabled={saving.isSending}
              wrapperClassName="!mb-0"
            />
            {tier === SubscriptionTier.BUSINESS ? (
              <Text variant="small" tone="muted" className="mt-1 max-lg:hidden">
                Buyers see this as Team plan
              </Text>
            ) : null}
          </NowAfterRow>
          <NowAfterRow
            label="Seats"
            now={plan ? plan.seats.toLocaleString("en-US") : "None"}
            note={`${org.seats_in_use.toLocaleString("en-US")} in use`}
            change={getKind("seats")}
          >
            <Input
              id="change-plan-seats"
              label="Seats"
              hideLabel
              type="number"
              size="small"
              textSize="body-lg"
              min={1}
              step={1}
              value={seats}
              disabled={saving.isSending}
              onChange={(event) => {
                setSeats(event.target.value);
                saving.clearError();
              }}
              wrapperClassName="!mb-0"
            />
          </NowAfterRow>
          <NowAfterRow
            label="Last day"
            now={describeLastDay(plan)}
            change={getKind("last-day")}
          >
            <Input
              id="change-plan-last-day"
              label="Last day"
              hideLabel
              type="date"
              size="small"
              textSize="body-lg"
              value={lastDay}
              disabled={saving.isSending || hasNoLastDay}
              onChange={(event) => {
                setLastDay(event.target.value);
                saving.clearError();
              }}
              wrapperClassName="!mb-0"
            />
            <label className="mt-2 flex items-center gap-2">
              <Checkbox
                checked={hasNoLastDay}
                disabled={saving.isSending}
                onCheckedChange={(checked) => {
                  setHasNoLastDay(checked === true);
                  if (checked === true) setLastDay("");
                  saving.clearError();
                }}
              />
              <Text variant="body" as="span" tone="secondary">
                No last day
              </Text>
            </label>
          </NowAfterRow>
        </div>
      </div>
      {getSeatsError(seats) ? (
        <Text variant="small" weight="medium" tone="error">
          {getSeatsError(seats)}
        </Text>
      ) : null}
      {/* Not yet when a first plan is only just begun. */}
      {!hasNoLastDay && !lastDay && (plan || tier) ? (
        <Text variant="small" weight="medium" tone="error">
          Choose the last day, or tick No last day.
        </Text>
      ) : null}
      {tooFew ? (
        <Alert variant="warning">
          <AlertDescription>{tooFew}</AlertDescription>
        </Alert>
      ) : null}
      {hasPassed ? (
        <Alert variant="warning">
          <AlertDescription className="break-words">
            {`${formatLastDay(next.endsAt!)} has passed, so ${org.name} is read-only and nobody can be invited.`}
          </AlertDescription>
        </Alert>
      ) : null}
      {summary ? (
        <Text variant="body" tone="secondary">
          {summary}
        </Text>
      ) : null}
    </StaffDialog>
  );
}

function describeLastDay(plan: OrgPlanView | null) {
  if (!plan) return "None";
  return plan.ends_at ? formatLastDay(plan.ends_at) : "No last day";
}
