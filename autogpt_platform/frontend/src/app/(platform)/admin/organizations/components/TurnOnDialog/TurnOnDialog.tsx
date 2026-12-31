"use client";

import {
  Avatar,
  AvatarFallback,
  AvatarImage,
} from "@/components/atoms/Avatar/Avatar";
import type { OrgPlanSummary } from "@/app/api/__generated__/models/orgPlanSummary";
import { Button } from "@/components/atoms/Button/Button";
import { Icon } from "@/components/atoms/Icon/Icon";
import { Input } from "@/components/atoms/Input/Input";
import { Text } from "@/components/atoms/Text/Text";
import { Alert, AlertDescription } from "@/components/molecules/Alert/Alert";
import { Dialog } from "@/components/molecules/Dialog/Dialog";
import { Mail01Icon } from "@hugeicons/core-free-icons";
import { getDisplayName } from "../../../users/helpers";
import { formatDay } from "../../dates";
import { NOTE_MAX_LENGTH } from "../../plan";
import { useShowEnd } from "../../useShowEnd";
import { AddressField, CheckFailed } from "../AddressCheck/AddressField";
import { type CheckedAccount, getOwned } from "../AddressCheck/checkAddress";
import { EffectLine } from "../EffectLine";
import { useTurnOn } from "./useTurnOn";

interface Props {
  initialEmail?: string;
  /** The usual job instead: a plan and access together. */
  onSetUp: (email: string | undefined, userID: string | undefined) => void;
  onClose: () => void;
}

/** Asks before staff turn organizations on for an account with no plan. */
export function TurnOnDialog({ initialEmail, onSetUp, onClose }: Props) {
  const on = useTurnOn({ initialEmail, onClose });
  const { check, user } = on;
  const endRef = useShowEnd<HTMLDivElement>(on.error);

  return (
    <Dialog
      title="Turn on without a plan?"
      styling={{ maxWidth: "34rem" }}
      controlled={{
        isOpen: true,
        set: (open) => {
          if (!open && !on.isSending) onClose();
        },
      }}
    >
      <Dialog.Content>
        {/* Keeps the account's address out of what clicks and replays record. */}
        <div
          ref={endRef}
          className="ph-no-capture flex flex-col gap-4 px-1 pb-1"
        >
          <AddressField
            id="turn-on-account"
            label="Account email"
            check={check}
            disabled={on.isSending}
          />
          {check.isFailed ? (
            <CheckFailed
              onRetry={check.isRefused ? undefined : check.check}
              disabled={on.isSending}
            >
              {check.failure}
            </CheckFailed>
          ) : null}
          {check.isKnown && !check.account ? <NoAccount /> : null}
          {user && check.account ? (
            <>
              <Account account={check.account} />
              {on.isOnAlready ? (
                <Text variant="body" tone="secondary" className="break-words">
                  {`Organizations are on for ${user.email} already.`}
                </Text>
              ) : on.isStatusFailed ? (
                <CheckFailed
                  onRetry={on.loadStatusAgain}
                  disabled={on.isSending}
                >
                  {
                    "Couldn't load whether organizations are on for them already."
                  }
                </CheckFailed>
              ) : (
                <WhatTheyGet account={check.account} />
              )}
            </>
          ) : null}
          {user && !on.isOnAlready ? (
            <Input
              id="turn-on-reason"
              label="Reason"
              labelVariant="body"
              size="small"
              textSize="body-lg"
              hint="Needed. Shown on the list"
              placeholder="Testing team pages before the sale"
              autoComplete="off"
              maxLength={NOTE_MAX_LENGTH}
              value={on.reason}
              disabled={on.isSending}
              onChange={(event) => on.setReason(event.target.value)}
              wrapperClassName="!mb-0"
            />
          ) : null}
          {/* Stays in view at the foot of a dialog that scrolls. */}
          <div className="sticky -bottom-1 z-raised -mx-1 -mb-1 flex flex-col bg-surface px-1 pb-1">
            {on.error ? (
              <Alert variant="error">
                <AlertDescription className="break-words">
                  {on.error}
                </AlertDescription>
              </Alert>
            ) : null}
            <Dialog.Footer className="max-lg:flex-col-reverse max-lg:items-stretch">
              <Button
                type="button"
                variant="secondary"
                size="small"
                loading={on.isSending}
                disabled={!on.canTurnOn}
                onClick={on.turnOn}
              >
                Turn on without a plan
              </Button>
              <Button
                type="button"
                size="small"
                disabled={on.isSending}
                onClick={() => onSetUp(check.address.trim(), user?.id)}
              >
                Set up a customer instead
              </Button>
            </Dialog.Footer>
          </div>
        </div>
      </Dialog.Content>
    </Dialog>
  );
}

function Account({ account }: { account: CheckedAccount }) {
  const { user } = account;
  const owned = getOwned(account).map((org) => org.name);

  return (
    <div className="flex items-center gap-3 rounded-xl border border-border-base bg-surface-muted px-3 py-3">
      <Avatar className="size-10 shrink-0">
        {user.image ? <AvatarImage src={user.image} alt="" /> : null}
        <AvatarFallback>{user.email}</AvatarFallback>
      </Avatar>
      <div className="flex min-w-0 flex-1 flex-col">
        <Text variant="body" weight="medium" className="break-words">
          {getDisplayName(user)}
        </Text>
        <Text variant="small" tone="secondary" className="break-words">
          {`Account made ${formatDay(user.createdAt)} · ${owned.length > 0 ? `owns ${owned.join(", ")}` : "owns no organization"}`}
        </Text>
      </div>
    </div>
  );
}

function NoAccount() {
  return (
    <div className="flex items-center gap-3 rounded-xl border border-border-base bg-surface-muted px-3 py-3">
      <span
        aria-hidden="true"
        className="flex size-10 shrink-0 items-center justify-center rounded-full border border-dashed border-border-strong"
      >
        <Icon icon={Mail01Icon} size={18} tone="muted" />
      </span>
      <Text variant="body" tone="secondary" className="min-w-0 flex-1">
        No account signs in with this address. Access can only be given to
        someone who has signed up.
      </Text>
    </div>
  );
}

// True until creating an organization needs a plan: then they can only ask for
// one.
function WhatTheyGet({ account }: { account: CheckedAccount }) {
  return (
    <div className="flex flex-col gap-2">
      <Text variant="body" tone="secondary" className="break-words">
        {`What ${account.user.email} gets:`}
      </Text>
      <ul className="flex flex-col gap-2">
        <EffectLine>They can create an organization.</EffectLine>
        <EffectLine isNot>
          {"It has no plan, so it can't invite anyone or run workflows."}
        </EffectLine>
        {getOwned(account).map((org) => {
          const line = describeOwned(org);
          return line ? (
            <EffectLine key={org.org_id} isNot={org.plan === null}>
              {line}
            </EffectLine>
          ) : null;
        })}
      </ul>
    </div>
  );
}

// Turning the account on turns on what it owns too.
function describeOwned({ name, plan, access_enabled: isOn }: OrgPlanSummary) {
  const nothing = "so it can't invite anyone or run workflows.";
  if (plan) return isOn ? null : `${name}, which they own, turns on too.`;
  return isOn
    ? `${name}, which they own, has no plan, ${nothing}`
    : `${name}, which they own, turns on too. It has no plan, ${nothing}`;
}
