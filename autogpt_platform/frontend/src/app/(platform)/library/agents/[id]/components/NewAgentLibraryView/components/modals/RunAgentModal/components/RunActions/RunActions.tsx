import React from "react";
import { Button } from "@/components/atoms/Button/Button";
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
  /** The organization can't run anything now: its plan has ended. */
  isBlocked?: boolean;
  scheduleButton?: React.ReactNode;
}

export function RunActions({
  defaultRunType,
  onRun,
  onSimulate,
  isExecuting = false,
  isSettingUpTrigger = false,
  isRunReady = true,
  isBlocked = false,
  scheduleButton,
}: Props) {
  const isTrigger =
    defaultRunType === "automatic-trigger" ||
    defaultRunType === "manual-trigger";

  return (
    // On a narrow screen, Simulate wraps above the grouped main actions
    <div className="flex flex-wrap items-center justify-end gap-3">
      {!isTrigger && onSimulate && (
        <Button
          variant="ghost"
          tone="quiet-warning"
          onClick={onSimulate}
          disabled={isExecuting || isSettingUpTrigger || isBlocked}
          loading={isExecuting}
        >
          <Icon icon={FlaskConicalIcon} size={16} />
          Simulate
        </Button>
      )}
      <div className="flex flex-wrap justify-end gap-3">
        {scheduleButton}
        <Button
          variant="primary"
          onClick={onRun}
          disabled={
            !isRunReady || isExecuting || isSettingUpTrigger || isBlocked
          }
          loading={isExecuting || isSettingUpTrigger}
        >
          {isTrigger ? "Set up Trigger" : "Start Task"}
        </Button>
      </div>
    </div>
  );
}
