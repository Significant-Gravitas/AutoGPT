import type { PendingCustomerSetup } from "@/app/api/__generated__/models/pendingCustomerSetup";
import { Text } from "@/components/atoms/Text/Text";
import { formatDollars } from "../../TeamPlans/helpers";
import { describeCredits, describeTerms } from "../../CustomerSetups/helpers";

interface Props {
  setup: PendingCustomerSetup;
}

/** Whose setup a dialog is about, and what they get. */
export function AboutSetup({ setup }: Props) {
  return (
    <div className="flex flex-col gap-0.5 rounded-xl border border-border-base bg-surface-muted px-4 py-3">
      <Text variant="body" weight="medium" className="break-all">
        {setup.email}
      </Text>
      <Text variant="small" tone="secondary" className="break-words">
        {describeTerms(setup)}
        {setup.credits ? (
          <>
            {" · "}
            <span className="inline-block max-w-full">
              {describeCredits(setup.credits, setup.credit_reference)}
            </span>
          </>
        ) : null}
      </Text>
    </div>
  );
}

export function CreditsStay({ setup }: Props) {
  if (!setup.credits) return null;
  return (
    <Text variant="small" tone="muted">
      {`The ${formatDollars(setup.credits)} can't be taken back here.`}
    </Text>
  );
}
