import { CronScheduler } from "@/app/(platform)/library/agents/[id]/components/NewAgentLibraryView/components/modals/ScheduleAgentModal/components/CronScheduler/CronScheduler";
import { Button } from "@/components/atoms/Button/Button";
import { Input } from "@/components/atoms/Input/Input";
import { Text } from "@/components/atoms/Text/Text";
import { Dialog } from "@/components/molecules/Dialog/Dialog";
import { InformationCircleIcon } from "@hugeicons/core-free-icons";
import { Icon } from "@/components/atoms/Icon/Icon";
import { useCronSchedulerDialog } from "./useCronSchedulerDialog";
import { PlaceLabel } from "@/components/contextual/TeamPicker/PlaceLabel";
import {
  ACTION_WORDS,
  getActionLine,
} from "@/components/contextual/TeamPicker/teamActions";

type CronSchedulerDialogProps = {
  open: boolean;
  setOpen: (open: boolean) => void;
  inputs: Record<string, any>;
  credentials: Record<string, any>;
  defaultCronExpression?: string;
  title?: string;
};

export function CronSchedulerDialog({
  open,
  setOpen,

  defaultCronExpression = "",
  title = "Schedule Workflow",
  inputs,
  credentials,
}: CronSchedulerDialogProps) {
  const {
    cronExpression,
    setCronExpression,
    userTimezone,
    timezoneDisplay,
    handleCreateSchedule,
    scheduleName,
    setScheduleName,
    scheduleNameError,
    isCreatingSchedule,
    place,
    isReady,
  } = useCronSchedulerDialog({
    open,
    setOpen,
    inputs,
    credentials,
    defaultCronExpression,
  });
  return (
    <Dialog
      controlled={{ isOpen: open, set: setOpen }}
      title={title}
      styling={{ maxWidth: "600px", minWidth: "600px" }}
    >
      <Dialog.Content>
        <div className="flex flex-col gap-4">
          <Input
            id="schedule-name"
            label="Schedule Name"
            placeholder="Enter schedule name"
            size="small"
            className="max-w-80"
            value={scheduleName}
            onChange={(e) => setScheduleName(e.target.value)}
            error={scheduleNameError}
          />

          <CronScheduler
            onCronExpressionChange={setCronExpression}
            initialCronExpression={defaultCronExpression}
            key={`${open}-${defaultCronExpression}`}
          />

          {/* Timezone info */}
          {userTimezone === "not-set" ? (
            <div className="flex items-center gap-2 rounded-xlarge border border-warning-border bg-warning-surface p-3">
              <span className="flex text-warning-foreground">
                <Icon
                  aria-hidden
                  icon={InformationCircleIcon}
                  className="h-4 w-4"
                />
              </span>
              <Text variant="body" tone="warning">
                No timezone set. Schedule will run in UTC.
                <a href="/settings/account" className="ml-1 underline">
                  <Text variant="body" as="span" tone="inherit">
                    Set your timezone
                  </Text>
                </a>
              </Text>
            </div>
          ) : (
            <div className="flex items-center gap-2 rounded-xlarge bg-surface-hover/50 p-3">
              <span className="flex text-foreground-tertiary">
                <Icon
                  aria-hidden
                  icon={InformationCircleIcon}
                  className="h-4 w-4"
                />
              </span>
              <Text variant="body">
                Schedule will run in your timezone:{" "}
                <Text variant="body" weight="medium" as="span">
                  {timezoneDisplay}
                </Text>
              </Text>
            </div>
          )}
        </div>
        <div className="mt-8 flex justify-end space-x-2">
          <Button
            variant="outline"
            onClick={() => setOpen(false)}
            className="h-fit"
          >
            Cancel
          </Button>
          <Button
            loading={isCreatingSchedule}
            // The scheduler reports no expression while a field is invalid,
            // such as an interval of 45 minutes.
            disabled={isCreatingSchedule || !isReady || !cronExpression.trim()}
            onClick={handleCreateSchedule}
            className="h-fit min-w-0"
          >
            {isCreatingSchedule ? (
              ACTION_WORDS.schedule.busy
            ) : place ? (
              <PlaceLabel action="schedule" place={place} />
            ) : (
              ACTION_WORDS.schedule.own
            )}
          </Button>
        </div>
        {place && (
          <Text variant="small" tone="secondary" className="mt-2 text-right">
            {getActionLine("schedule", place, 0)}
          </Text>
        )}
      </Dialog.Content>
    </Dialog>
  );
}
