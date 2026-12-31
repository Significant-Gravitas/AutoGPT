import { Mail01Icon, RefreshIcon } from "@hugeicons/core-free-icons";
import { useId, useState } from "react";

import type { OrgPlanStatus } from "@/app/api/__generated__/models/orgPlanStatus";
import { Button } from "@/components/atoms/Button/Button";
import { Icon } from "@/components/atoms/Icon/Icon";
import { Text } from "@/components/atoms/Text/Text";
import { BillingLink } from "@/services/usageExperience/BillingLink";

import {
  getCardCopy,
  PLAN_EMAIL_PATH,
  type PlanNoticeKind,
} from "./helpers";

interface Props {
  kind: PlanNoticeKind;
  status: OrgPlanStatus;
  /** Resolves to whether the plan could be read. */
  onCheckAgain: () => Promise<boolean>;
}

/** Over Home's message box, while the plan keeps it off. */
export function PlanCard({ kind, status, onCheckAgain }: Props) {
  const [check, setCheck] = useState<"checking" | "checked" | null>(null);
  const titleId = useId();
  const { title, description, action, stillOff } = getCardCopy(kind, status);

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
      <div className="flex flex-wrap items-center gap-2">
        <BillingLink
          organizationId={status.org_id}
          href={status.can_renew ? PLAN_EMAIL_PATH : undefined}
          variant="primary"
          size="small"
        >
          <Icon icon={Mail01Icon} size={16} />
          {action}
        </BillingLink>
        {status.can_renew ? (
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
        ) : null}
      </div>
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
