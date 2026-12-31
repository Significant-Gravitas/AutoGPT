import {
  Cancel01Icon,
  InformationCircleIcon,
} from "@hugeicons/core-free-icons";

import { Button } from "@/components/atoms/Button/Button";
import { Icon } from "@/components/atoms/Icon/Icon";
import { Text } from "@/components/atoms/Text/Text";
import { AskOwner } from "@/components/contextual/PlanContact/AskOwner";
import { EmailAutoGPT } from "@/components/contextual/PlanContact/EmailAutoGPT";

import type { PlanStripProps } from "./usePlanStrip";

/** On top of Home's message box, which still works: the plan ends soon, or has
 *  ended with its grace days still to run. */
export function PlanStrip({
  organizationId,
  message,
  canRenew,
  isGrace,
  onClose,
}: PlanStripProps) {
  return (
    <section
      aria-label={isGrace ? "Plan ended" : "Plan ending"}
      className="flex items-start gap-3 text-left"
      data-testid="plan-strip"
    >
      <Icon
        icon={InformationCircleIcon}
        size={18}
        tone="secondary"
        className="mt-0.5 shrink-0"
      />
      <div className="flex min-w-0 flex-1 flex-col items-start gap-x-6 gap-y-1 md:flex-row md:justify-between">
        {/* Its days pass, and its plan ends, while Home is open. */}
        <Text variant="body" aria-live="polite" className="min-w-0 break-words">
          {message}
        </Text>
        {canRenew ? (
          <EmailAutoGPT organizationID={organizationId} look="strip" />
        ) : isGrace ? (
          <AskOwner organizationID={organizationId} look="strip" />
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
