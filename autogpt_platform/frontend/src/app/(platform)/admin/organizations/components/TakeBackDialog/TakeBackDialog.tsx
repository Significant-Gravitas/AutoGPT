"use client";

import type { OrgPlanSummary } from "@/app/api/__generated__/models/orgPlanSummary";
import type { OrgPlanView } from "@/app/api/__generated__/models/orgPlanView";
import type { PendingCustomerSetup } from "@/app/api/__generated__/models/pendingCustomerSetup";
import { Button } from "@/components/atoms/Button/Button";
import { Skeleton } from "@/components/atoms/Skeleton/Skeleton";
import { Text } from "@/components/atoms/Text/Text";
import { type ReactNode, useState } from "react";
import { getPlanName, pluralize } from "../../../users/helpers";
import { formatDollars } from "../../dollars";
import { isCanceled } from "../../plan";
import { fitsButton, nameInTitle, possessive } from "../CustomerSetups/names";
import { EffectLine } from "../EffectLine";
import { OrganizationHead } from "../OrganizationHead";
import { StaffDialog } from "../StaffDialog";
import { TypedName } from "../TypedName";
import { useTakeBack } from "./useTakeBack";

interface Props {
  org: OrgPlanSummary;
  plan: OrgPlanView;
  setups: PendingCustomerSetup[] | undefined;
  /** The setup's invoice, when it was given just now. Otherwise the page can't
   * tell whether it gave credits. */
  invoice?: string;
  onClose: () => void;
}

export function TakeBackDialog({ org, plan, setups, invoice, onClose }: Props) {
  const [isNameTyped, setIsNameTyped] = useState(false);
  const back = useTakeBack({ org, plan, setups, onClose });
  const { goesToo, why } = back.ownerAccess;
  const what = org.from_setup ? "setup" : "plan";
  const isKnown = !back.isLoading && !back.isError;

  return (
    <StaffDialog
      title={`Take back ${possessive(nameInTitle(org.name))} ${what}?`}
      maxWidth="34rem"
      error={back.error}
      keepLabel={back.error ? "Close" : "Keep it"}
      actionLabel={
        back.error
          ? "Try again"
          : fitsButton(org.name)
            ? `Take back ${possessive(org.name)} ${what}`
            : `Take back this ${what}`
      }
      isDestructive
      isOff={!isNameTyped || !isKnown}
      isSending={back.isSending}
      onAction={back.takeBack}
      onClose={onClose}
      needed={
        <TypedName
          name={org.name}
          label={`Type ${org.name} to take it back`}
          disabled={back.isSending}
          onChange={setIsNameTyped}
        />
      }
    >
      <OrganizationHead org={org} />
      <Effects title="It does this">
        {isCanceled(plan) ? null : (
          <EffectLine>
            {`Cancels the ${getPlanName(plan.tier)} plan. Nobody can be invited or accept.`}
          </EffectLine>
        )}
        {isKnown ? (
          <EffectLine>
            {`Turns organizations off for ${goesToo ? `${org.owner_email} and for ` : ""}${org.name}, within a minute. Its members stop seeing it, unless they have organizations another way.`}
          </EffectLine>
        ) : null}
      </Effects>
      {back.isLoading ? <Skeleton className="h-5 w-3/4 rounded" /> : null}
      {back.isError ? (
        <div className="flex items-center justify-between gap-3">
          <Text variant="body" tone="secondary">
            {"Couldn't load what else its owner has."}
          </Text>
          <Button
            type="button"
            variant="secondary"
            size="small"
            onClick={back.retry}
            className="shrink-0"
          >
            Retry
          </Button>
        </div>
      ) : null}
      {why ? (
        <Text variant="small" tone="muted" className="break-words">
          {why}
        </Text>
      ) : null}
      {org.balance > 0 ? (
        <Effects title="It can't do this">
          <EffectLine isNot>
            {`Take back ${invoice ? "the credits it gave" : "credits"}. ${possessive(org.name)} balance stays as it is, ${formatDollars(org.balance)}.`}
          </EffectLine>
          {invoice ? (
            <EffectLine isNot>
              {`Free ${invoice}. It stays used, so it can't add credits for the right customer.`}
            </EffectLine>
          ) : null}
        </Effects>
      ) : null}
      <Text variant="body" tone="secondary" className="break-words">
        {`${org.name}, its ${pluralize(org.members, "member")} and their work are kept. To bring it back, start its plan again and turn organizations on for it, both in its record.`}
      </Text>
    </StaffDialog>
  );
}

function Effects({ title, children }: { title: string; children: ReactNode }) {
  return (
    <div className="flex flex-col gap-2">
      <Text variant="small" as="h3" weight="medium" tone="muted">
        {title}
      </Text>
      <ul className="flex flex-col gap-2">{children}</ul>
    </div>
  );
}
