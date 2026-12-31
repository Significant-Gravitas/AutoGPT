import {
  Cancel01Icon,
  InformationCircleIcon,
} from "@hugeicons/core-free-icons";

import { Button } from "@/components/atoms/Button/Button";
import { Icon } from "@/components/atoms/Icon/Icon";
import { Text } from "@/components/atoms/Text/Text";
import { BillingLink } from "@/services/usageExperience/BillingLink";

import { PLAN_EMAIL_PATH } from "./helpers";
import type { EndingStrip } from "./useEndingStrip";

/** On top of Home's message box, which still works: the plan ends soon. */
export function PlanEndingStrip({
  organizationId,
  message,
  canRenew,
  onClose,
}: EndingStrip) {
  return (
    <section
      aria-label="Plan ending"
      className="flex items-start gap-3 text-left"
      data-testid="plan-ending-strip"
    >
      <Icon
        icon={InformationCircleIcon}
        size={18}
        tone="secondary"
        className="mt-0.5 shrink-0"
      />
      <div className="flex min-w-0 flex-1 flex-col items-start gap-x-6 gap-y-1 md:flex-row md:justify-between">
        <Text variant="body" className="min-w-0 break-words">
          {message}
        </Text>
        {canRenew ? (
          <BillingLink
            organizationId={organizationId}
            href={PLAN_EMAIL_PATH}
            variant="link-quiet"
            size="inline"
            className="shrink-0"
          >
            Email AutoGPT to renew
          </BillingLink>
        ) : onClose ? (
          <Button
            type="button"
            variant="link-quiet"
            size="inline"
            className="shrink-0"
            onClick={onClose}
          >
            Got it
          </Button>
        ) : null}
      </div>
      {canRenew && onClose ? (
        <Button
          type="button"
          variant="ghost"
          size="icon-2xs"
          aria-label="Hide until tomorrow"
          onClick={onClose}
          className="shrink-0"
        >
          <Icon icon={Cancel01Icon} size={16} />
        </Button>
      ) : null}
    </section>
  );
}
