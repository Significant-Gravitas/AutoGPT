import React from "react";
import { Button } from "@/components/atoms/Button/Button";
import { ReadOnlyReasonTooltip } from "@/components/atoms/Tooltip/ReadOnlyReasonTooltip";
import { RunVariant } from "../../useAgentRunModal";
import { FlaskConicalIcon } from "@hugeicons/core-free-icons";
import { Icon } from "@/components/atoms/Icon/Icon";

interface Props {
  defaultRunType: RunVariant;
  onRun: () => void;
  onSimulate?: () => void;
  isExecuting?: boolean;
  isSettingUpTrigger?: boolean;
  isRunReady?: boolean;
  /** Why nothing can run now; the actions are then off. */
  offReason?: string | null;
  scheduleButton?: React.ReactNode;
}

export function RunActions({
  defaultRunType,
  onRun,
  onSimulate,
  isExecuting = false,
  isSettingUpTrigger = false,
  isRunReady = true,
  offReason = null,
  scheduleButton,
}: Props) {
  const isOff = offReason !== null;
  const isTrigger =
    defaultRunType === "automatic-trigger" ||
    defaultRunType === "manual-trigger";

  return (
    // On a narrow screen, Simulate wraps above the grouped main actions
    <div className="flex flex-wrap items-center justify-end gap-3">
      {!isTrigger && onSimulate && (
        <ReadOnlyReasonTooltip reason={offReason}>
          <Button
            variant="ghost"
            tone="quiet-warning"
            onClick={onSimulate}
            disabled={isExecuting || isSettingUpTrigger || isOff}
            loading={isExecuting}
          >
            <Icon icon={FlaskConicalIcon} size={16} />
            Simulate
          </Button>
        </ReadOnlyReasonTooltip>
      )}
      <div className="flex flex-wrap justify-end gap-3">
        {scheduleButton}
        <ReadOnlyReasonTooltip reason={offReason}>
          <Button
            variant="primary"
            onClick={onRun}
            disabled={!isRunReady || isExecuting || isSettingUpTrigger || isOff}
            loading={isExecuting || isSettingUpTrigger}
          >
            {isTrigger ? "Set up Trigger" : "Start Task"}
          </Button>
        </ReadOnlyReasonTooltip>
      </div>
    </div>
  );
}
