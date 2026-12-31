import { RefreshIcon } from "@hugeicons/core-free-icons";
import { useId, useState } from "react";

import { Button } from "@/components/atoms/Button/Button";
import { Skeleton } from "@/components/atoms/Skeleton/Skeleton";
import { Text } from "@/components/atoms/Text/Text";
import { AskOwner } from "@/components/contextual/PlanContact/AskOwner";
import { EmailAutoGPT } from "@/components/contextual/PlanContact/EmailAutoGPT";

import { useOrgPeople } from "@/services/org-team/useOrgPeople";
import { useOrgPlan } from "@/services/org-team/useOrgPlan";

import { getCardCopy, type PlanNotice } from "./helpers";

interface Props {
  notice: PlanNotice;
  /** Resolves to whether the plan could be read. */
  onCheckAgain: () => Promise<boolean>;
}

/** Over Home's message box, while the plan keeps it off. */
export function PlanCard({ notice, onCheckAgain }: Props) {
  const [check, setCheck] = useState<"checking" | "checked" | null>(null);
  const titleId = useId();
  const { title, description, stillOff } = getCardCopy(notice);
  const { canRenew } = notice;

  async function checkAgain() {
    setCheck("checking");
    setCheck((await onCheckAgain()) ? "checked" : null);
  }

  return (
    <section
      aria-labelledby={titleId}
      className="mb-3 flex flex-col gap-4 rounded-3xl border border-border-base bg-surface p-5 text-left shadow-sm"
    >
      <div className="flex flex-col gap-1.5">
        <Text
          id={titleId}
          variant="large"
          weight="semibold"
          as="h2"
          className="break-words"
        >
          {title}
        </Text>
        <Text variant="body" tone="secondary" className="break-words">
          {description}
        </Text>
      </div>
      {canRenew ? (
        <div className="flex flex-wrap items-center gap-2">
          <ContactButton notice={notice} />
          <Button
            variant="ghost"
            size="small"
            tone="secondary"
            leadingIcon={RefreshIcon}
            loading={check === "checking"}
            onClick={() => void checkAgain()}
          >
            {check === "checking" ? "Checking" : "Check again"}
          </Button>
        </div>
      ) : (
        <div className="flex empty:hidden">
          <ContactButton notice={notice} />
        </div>
      )}
      <div role="status" className="empty:hidden">
        {check === "checked" ? (
          <Text variant="small" tone="secondary">
            {stillOff}
          </Text>
        ) : null}
      </div>
    </section>
  );
}

// The message says the plan and who writes it, so the button waits for both.
function ContactButton({ notice }: Pick<Props, "notice">) {
  const { organizationId, canRenew } = notice;
  const { isLoading: isPlanLoading } = useOrgPlan(organizationId);
  const { isLoading: arePeopleLoading } = useOrgPeople(organizationId);
  if (isPlanLoading || arePeopleLoading) {
    return (
      <Skeleton
        data-testid="plan-button-loading"
        className={canRenew ? "h-9 w-52 rounded-pill" : "h-9 w-32 rounded-pill"}
      />
    );
  }
  return canRenew ? (
    <EmailAutoGPT organizationID={organizationId} look="card" />
  ) : (
    <AskOwner organizationID={organizationId} look="card" />
  );
}
