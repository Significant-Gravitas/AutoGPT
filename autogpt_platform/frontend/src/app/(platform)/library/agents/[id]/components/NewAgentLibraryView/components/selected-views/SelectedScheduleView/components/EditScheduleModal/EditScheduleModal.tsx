"use client";

import React from "react";
import { Dialog } from "@/components/molecules/Dialog/Dialog";
import { Button } from "@/components/atoms/Button/Button";
import { Input } from "@/components/atoms/Input/Input";
import { MultiToggle } from "@/components/molecules/MultiToggle/MultiToggle";
import { Select } from "@/components/atoms/Select/Select";
import { Text } from "@/components/atoms/Text/Text";
import { GraphExecutionJobInfo } from "@/app/api/__generated__/models/graphExecutionJobInfo";
import type { LibraryAgent } from "@/app/api/__generated__/models/libraryAgent";
import { useEditScheduleModal } from "./useEditScheduleModal";
import { ReadOnlyReasonTooltip } from "@/components/atoms/Tooltip/ReadOnlyReasonTooltip";
import { EditScheduleKeys } from "./components/EditScheduleKeys";
import { PencilEdit02Icon } from "@hugeicons/core-free-icons";
import { Icon } from "@/components/atoms/Icon/Icon";
import { getTimezoneDisplayName } from "@/lib/timezone-utils";

type Props = {
  graphId: string;
  schedule: GraphExecutionJobInfo;
  /** The library's workflow: with it, the dialog edits the schedule's keys. */
  agent?: LibraryAgent;
  triggerClassName?: string;
  iconOnly?: boolean;
  /** Why nothing can be saved now; Edit and Save are then off. */
  offReason?: string | null;
};

export function EditScheduleModal({
  graphId,
  schedule,
  agent,
  triggerClassName,
  iconOnly = false,
  offReason = null,
}: Props) {
  const {
    isOpen,
    setIsOpen,
    name,
    setName,
    canEditTiming,
    recurrenceLabel,
    repeat,
    setRepeat,
    selectedDays,
    setSelectedDays,
    time,
    setTime,
    errors,
    repeatOptions,
    dayItems,
    scheduleKeys,
    handleSave,
    isPending,
  } = useEditScheduleModal(graphId, schedule, agent);

  return (
    <Dialog
      title="Edit Schedule"
      controlled={{ isOpen, set: setIsOpen }}
      styling={{ maxWidth: "22rem" }}
    >
      {offReason ? (
        <ReadOnlyReasonTooltip reason={offReason}>
          <Button
            variant="icon"
            size="icon"
            aria-label="Edit schedule"
            withTooltip={false}
            disabled
          >
            <Icon icon={PencilEdit02Icon} size={18} />
          </Button>
        </ReadOnlyReasonTooltip>
      ) : (
        <Dialog.Trigger>
          {iconOnly ? (
            <Button variant="icon" size="icon" aria-label="Edit schedule">
              <Icon icon={PencilEdit02Icon} size={18} />
            </Button>
          ) : (
            <Button
              variant="ghost"
              size="small"
              // oxlint-disable-next-line design-system/require-static-classes -- callers outside library pass layout/size overrides
              className={triggerClassName ?? "absolute -top-2 -right-2"}
            >
              <Icon icon={PencilEdit02Icon} className="size-4" /> Edit schedule
            </Button>
          )}
        </Dialog.Trigger>
      )}
      <Dialog.Content>
        <div className="flex flex-col gap-6">
          <Input
            id="schedule-name"
            label="Name"
            value={name}
            onChange={(e) => setName(e.target.value)}
            error={errors.scheduleName}
          />
          {canEditTiming ? (
            <>
              <Select
                id="repeat"
                label="Repeats"
                value={repeat}
                onValueChange={setRepeat}
                options={repeatOptions}
              />
              {repeat === "weekly" && (
                <div className="flex flex-col gap-1">
                  <MultiToggle
                    items={dayItems}
                    selectedValues={selectedDays}
                    onChange={setSelectedDays}
                    aria-label="Select days"
                  />
                  {errors.days && (
                    <Text variant="small" tone="danger" role="alert">
                      {errors.days}
                    </Text>
                  )}
                </div>
              )}
              <Input
                id="schedule-time"
                label="At"
                value={time}
                onChange={(e) => setTime(e.target.value.trim())}
                placeholder="00:00"
                error={errors.time}
                hint={`Time in ${getTimezoneDisplayName(schedule.timezone || "UTC")}`}
              />
            </>
          ) : (
            <Text variant="body" tone="muted">
              Repeats {recurrenceLabel.toLowerCase()}. This timing can&apos;t be
              changed here, so saving keeps it.
            </Text>
          )}
          {scheduleKeys.showsKeys ? (
            <EditScheduleKeys
              scheduleKeys={scheduleKeys}
              inputValues={schedule.input_data}
              error={errors.keys}
            />
          ) : null}
          {scheduleKeys.showsExpertNote ? (
            <Text variant="body" tone="muted">
              This schedule runs for an expert, so it can only use keys
              you&apos;ve given that expert. Its keys can&apos;t be changed
              here.
            </Text>
          ) : null}
        </div>
        <Dialog.Footer>
          <div className="flex w-full justify-end gap-2">
            <Button
              variant="secondary"
              size="small"
              onClick={() => setIsOpen(false)}
              className="min-w-32"
            >
              Cancel
            </Button>
            {/* Open since before the plan was known. */}
            <ReadOnlyReasonTooltip reason={offReason}>
              <Button
                variant="primary"
                size="small"
                onClick={handleSave}
                loading={isPending}
                disabled={offReason !== null}
                className="min-w-32"
              >
                {isPending ? "Saving…" : "Save"}
              </Button>
            </ReadOnlyReasonTooltip>
          </div>
        </Dialog.Footer>
      </Dialog.Content>
    </Dialog>
  );
}
