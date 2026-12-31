"use client";

import type { OrgPlanSummary } from "@/app/api/__generated__/models/orgPlanSummary";
import type { PendingCustomerSetup } from "@/app/api/__generated__/models/pendingCustomerSetup";
import { Button } from "@/components/atoms/Button/Button";
import { Icon } from "@/components/atoms/Icon/Icon";
import { Text } from "@/components/atoms/Text/Text";
import { useAuth } from "@/lib/auth/hooks/useAuth";
import { Copy01Icon, Tick02Icon } from "@hugeicons/core-free-icons";
import type { ReactNode } from "react";
import {
  describeCredits,
  describeEnd,
  describePlan,
} from "../CustomerSetups/helpers";
import {
  getBuyerMessage,
  getGivenMessage,
  getStaffName,
} from "../CustomerSetups/message";
import { useCopyMessage } from "../CustomerSetups/useCopyMessage";
import type { CustomerJob } from "../CustomerRecord/components/CustomerDialogs";
import { CustomerPanel } from "../CustomerPanel";
import { FactLine } from "../FactLine";
import {
  describeGiven,
  describeRow,
  describeWaiting,
  describeWhen,
  getGivenTerms,
  GONE,
  type Saved,
} from "./helpers";

interface Props {
  saved: Saved;
  /** The setup as it is in the list now, while it waits. */
  setup?: PendingCustomerSetup;
  /** It left the list: they have their plan, or somebody canceled it. */
  isGone: boolean;
  onChange: (setup: PendingCustomerSetup) => void;
  onCancel: (setup: PendingCustomerSetup) => void;
  /** Opens the record of an organization that has its plan, with a dialog if
   * one is named. */
  onOpen: (org: OrgPlanSummary, job?: CustomerJob, invoice?: string) => void;
  onClose: () => void;
}

/** What a save came to, with the message for the buyer. It stays until staff
 * close it. */
export function Receipt({
  saved,
  setup,
  isGone,
  onChange,
  onCancel,
  onOpen,
  onClose,
}: Props) {
  const { user } = useAuth();
  const { organization } = saved.result;
  const when = describeWhen(saved.savedAt, getStaffName(user));

  if (organization) {
    const terms = getGivenTerms(organization, saved);
    return (
      <ReceiptPanel
        title={`${organization.name} is ready for ${saved.email}`}
        detail={`${describeGiven(saved)} ${when}`}
        email={saved.email}
        message={getGivenMessage(
          {
            email: saved.email,
            organization,
            isNewOrganization: saved.result.organization_created ?? false,
            credits: terms.credits,
          },
          user,
        )}
        plan={describePlan(terms.tier, terms.seats)}
        lastDay={describeEnd(terms.endsAt)}
        credits={describeCredits(terms.credits, terms.invoice)}
        onClose={onClose}
        somethingWrong={
          <>
            <Button
              variant="ghost"
              size="small"
              tone="quiet"
              onClick={() => onOpen(organization, "change-plan")}
            >
              Change plan
            </Button>
            <Button
              variant="ghost"
              size="small"
              tone="quiet"
              onClick={() =>
                onOpen(organization, "take-back", terms.invoice ?? undefined)
              }
            >
              Take it back
            </Button>
          </>
        }
        link={
          <Button
            variant="link"
            size="inline"
            onClick={() => onOpen(organization)}
          >
            {`Open ${organization.name}`}
          </Button>
        }
      />
    );
  }

  const pending = setup ?? saved.result.pending;
  if (!pending) return null;
  return (
    <ReceiptPanel
      title={isGone ? `Saved, for ${pending.email}.` : describeWaiting(pending)}
      detail={`${when} ${isGone ? GONE : describeRow(pending)}`}
      email={pending.email}
      message={isGone ? null : getBuyerMessage(pending, user)}
      plan={describePlan(pending.tier, pending.seats)}
      lastDay={describeEnd(pending.ends_at)}
      credits={describeCredits(pending.credits, pending.credit_reference)}
      onClose={onClose}
      somethingWrong={
        isGone ? null : (
          <>
            <Button
              variant="ghost"
              size="small"
              tone="quiet"
              onClick={() => onChange(pending)}
            >
              Change it
            </Button>
            <Button
              variant="ghost"
              size="small"
              tone="quiet"
              onClick={() => onCancel(pending)}
            >
              Cancel setup
            </Button>
          </>
        )
      }
    />
  );
}

interface ReceiptPanelProps {
  title: string;
  detail: string;
  email: string;
  message: string | null;
  plan: string;
  lastDay: string;
  credits: string;
  somethingWrong?: ReactNode;
  link?: ReactNode;
  onClose: () => void;
}

function ReceiptPanel({
  title,
  detail,
  email,
  message,
  plan,
  lastDay,
  credits,
  somethingWrong,
  link,
  onClose,
}: ReceiptPanelProps) {
  const copyMessage = useCopyMessage();

  return (
    <CustomerPanel
      title={title}
      mark={
        <span
          aria-hidden="true"
          className="flex size-8 shrink-0 items-center justify-center self-start rounded-full bg-success-surface"
        >
          <Icon icon={Tick02Icon} size={18} tone="success" />
        </span>
      }
      subtitle={
        <Text variant="small" tone="secondary" className="break-words">
          {detail}
        </Text>
      }
      onClose={onClose}
    >
      {message ? (
        <div className="flex flex-col gap-3 rounded-xl border border-border-base bg-surface-muted p-4">
          <div className="flex items-center justify-between gap-3 max-md:flex-col max-md:items-start">
            <Text variant="small" tone="muted">
              {"Message for the buyer. AutoGPT doesn't send it."}
            </Text>
            <Button
              size="small"
              leadingIcon={Copy01Icon}
              onClick={() => void copyMessage(message, email)}
              className="shrink-0"
            >
              Copy message
            </Button>
          </div>
          <Text variant="body" className="break-words whitespace-pre-line">
            {message}
          </Text>
        </div>
      ) : null}
      <dl className="flex flex-col divide-y divide-separator border-y border-separator">
        <FactLine label="Plan" value={plan} />
        <FactLine label="Last day" value={lastDay} />
        <FactLine label="Credits" value={credits} />
      </dl>
      {somethingWrong ? (
        <div className="flex flex-wrap items-center gap-x-1">
          <Text variant="small" as="span" tone="muted">
            Something wrong?
          </Text>
          {somethingWrong}
        </div>
      ) : null}
      {link ? <div>{link}</div> : null}
    </CustomerPanel>
  );
}
