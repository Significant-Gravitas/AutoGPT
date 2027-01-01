"use client";

import { Dialog } from "@/components/molecules/Dialog/Dialog";
import { Button } from "@/components/atoms/Button/Button";
import { useState } from "react";
import { ReadOnlyReasonTooltip } from "@/components/atoms/Tooltip/ReadOnlyReasonTooltip";
import { LibraryAgent } from "@/app/api/__generated__/models/libraryAgent";
import { ModalScheduleSection } from "./components/ModalScheduleSection/ModalScheduleSection";
import { ScheduleKeysNotice } from "./components/ScheduleKeysNotice/ScheduleKeysNotice";
import { useScheduleAgentModal } from "./useScheduleAgentModal";
import { useScheduleKeys } from "./useScheduleKeys";
import { GraphExecutionJobInfo } from "@/app/api/__generated__/models/graphExecutionJobInfo";

interface Props {
  isOpen: boolean;
  onClose: () => void;
  agent: LibraryAgent;
  inputValues: Record<string, any>;
  inputCredentials: Record<string, any>;
  /** The keys the run form shows, where the schedule can start on others. */
  formCredentials?: Record<string, any>;
  onScheduleCreated?: (schedule: GraphExecutionJobInfo) => void;
  /** Why nothing can be scheduled now; the button is then off. */
  offReason?: string | null;
}

export function ScheduleAgentModal({
  isOpen,
  onClose,
  agent,
  inputValues,
  inputCredentials,
  formCredentials,
  onScheduleCreated,
  offReason = null,
}: Props) {
  const [isScheduleFormValid, setIsScheduleFormValid] = useState(true);
  const {
    credentials,
    replacedKeys,
    usesFormKeys,
    handleUseFormKeys,
    resetKeys,
  } = useScheduleKeys(inputCredentials, formCredentials);

  const {
    scheduleName,
    cronExpression,
    isCreatingSchedule,
    handleSchedule,
    handleSetScheduleName,
    handleSetCronExpression,
    resetForm,
  } = useScheduleAgentModal(agent, inputValues, credentials, {
    onCreateSchedule: (schedule) => {
      onScheduleCreated?.(schedule);
    },
    onClose: () => {
      resetKeys();
      onClose();
    },
  });

  const canSchedule =
    scheduleName.trim() !== "" && isScheduleFormValid && cronExpression !== "";

  function handleClose() {
    resetForm();
    resetKeys();
    setIsScheduleFormValid(true);
    onClose();
  }

  async function handleScheduleClick() {
    if (!canSchedule) return;

    try {
      await handleSchedule(scheduleName, cronExpression);
    } catch (error) {
      // Error handling is done in the hook
      console.error("Failed to create schedule:", error);
    }
  }

  return (
    <Dialog
      title="Schedule Run"
      controlled={{ isOpen, set: handleClose }}
      styling={{ maxWidth: "600px", maxHeight: "90vh" }}
    >
      <Dialog.Content>
        <div className="flex h-full flex-col">
          {/* Content */}
          <div className="overflow-y-auto">
            <ModalScheduleSection
              scheduleName={scheduleName}
              cronExpression={cronExpression}
              recommendedScheduleCron={agent.recommended_schedule_cron}
              onScheduleNameChange={handleSetScheduleName}
              onCronExpressionChange={handleSetCronExpression}
              onValidityChange={setIsScheduleFormValid}
            />
            <ScheduleKeysNotice
              replacedKeys={replacedKeys}
              usesFormKeys={usesFormKeys}
              onUseFormKeys={handleUseFormKeys}
            />
          </div>

          {/* Footer */}
          <div className="flex items-center justify-end gap-3 pt-6">
            <Button
              variant="secondary"
              onClick={handleClose}
              disabled={isCreatingSchedule}
            >
              Cancel
            </Button>
            <ReadOnlyReasonTooltip reason={offReason}>
              <Button
                variant="primary"
                onClick={handleScheduleClick}
                loading={isCreatingSchedule}
                disabled={!canSchedule || offReason !== null}
              >
                Schedule
              </Button>
            </ReadOnlyReasonTooltip>
          </div>
        </div>
      </Dialog.Content>
    </Dialog>
  );
}
