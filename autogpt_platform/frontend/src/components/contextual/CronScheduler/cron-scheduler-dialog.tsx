import { useEffect, useState } from "react";
import { Text } from "@/components/atoms/Text/Text";
import { Button } from "@/components/atoms/Button/Button";
import { useToast } from "@/components/molecules/Toast/use-toast";
import { CronScheduler } from "@/components/contextual/CronScheduler/cron-scheduler";
import { Dialog } from "@/components/molecules/Dialog/Dialog";
import { getTimezoneDisplayName } from "@/lib/timezone-utils";
import { useUserTimezone } from "@/lib/hooks/useUserTimezone";
import { InformationCircleIcon } from "@hugeicons/core-free-icons";
import { Icon } from "@/components/atoms/Icon/Icon";

type CronSchedulerDialogProps = {
  open: boolean;
  setOpen: (open: boolean) => void;
  onSubmit: (cronExpression: string) => void;
  defaultCronExpression?: string;
  title?: string;
};

export function CronSchedulerDialog(props: CronSchedulerDialogProps) {
  const {
    open,
    setOpen,
    onSubmit,
    defaultCronExpression = "",
    title = "Schedule Task",
  } = props;

  const { toast } = useToast();
  const [cronExpression, setCronExpression] = useState<string>("");

  // Get user's timezone
  const userTimezone = useUserTimezone();
  const timezoneDisplay = getTimezoneDisplayName(userTimezone || "UTC");

  // Reset state when dialog opens
  useEffect(() => {
    if (open) {
      setCronExpression(defaultCronExpression);
    }
  }, [open, props, defaultCronExpression]);

  const handleDone = () => {
    // Validate cron expression before proceeding
    if (!cronExpression || cronExpression.trim() === "") {
      toast({
        variant: "destructive",
        title: "Invalid schedule",
        description: "Please enter a valid cron expression",
      });
      return;
    }

    onSubmit(cronExpression);
    setOpen(false);
  };

  return (
    <Dialog
      controlled={{ isOpen: open, set: setOpen }}
      title={title}
      styling={{ maxWidth: "600px" }}
    >
      <Dialog.Content>
        <div className="flex flex-col gap-4">
          <CronScheduler
            onCronExpressionChange={setCronExpression}
            initialCronExpression={defaultCronExpression}
            key={`${open}-${defaultCronExpression}`}
          />

          {/* Timezone info */}
          {userTimezone === "not-set" ? (
            <div className="flex items-center gap-2 rounded-md border border-warning-border bg-warning-surface p-3">
              <span className="flex text-warning-foreground">
                <Icon
                  aria-hidden
                  icon={InformationCircleIcon}
                  className="h-4 w-4"
                />
              </span>
              <Text variant="body" leading="5" tone="warning-strong">
                No timezone set. Schedule will run in UTC.
                <a href="/settings/account" className="ml-1 underline">
                  Set your timezone
                </a>
              </Text>
            </div>
          ) : (
            <div className="flex items-center gap-2 rounded-md bg-surface-hover/50 p-3">
              <span className="flex text-foreground-tertiary">
                <Icon
                  aria-hidden
                  icon={InformationCircleIcon}
                  className="h-4 w-4"
                />
              </span>
              <Text variant="body" leading="5" tone="muted">
                Schedule will run in your timezone:{" "}
                <span className="font-medium">{timezoneDisplay}</span>
              </Text>
            </div>
          )}
        </div>
        <div className="mt-8 flex justify-end space-x-2">
          <Button
            variant="compact-outline"
            size="compact"
            onClick={() => setOpen(false)}
          >
            Cancel
          </Button>
          <Button variant="compact-primary" size="compact" onClick={handleDone}>
            Done
          </Button>
        </div>
      </Dialog.Content>
    </Dialog>
  );
}

// Convenience components for common use cases
export function CronExpressionDialog({
  open,
  setOpen,
  onSubmit,
  defaultCronExpression,
  title = "Set Schedule",
}: {
  open: boolean;
  setOpen: (open: boolean) => void;
  onSubmit: (cronExpression: string) => void;
  defaultCronExpression?: string;
  title?: string;
}) {
  return (
    <CronSchedulerDialog
      open={open}
      setOpen={setOpen}
      onSubmit={onSubmit}
      defaultCronExpression={defaultCronExpression}
      title={title}
    />
  );
}
