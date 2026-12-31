import { Button } from "@/components/atoms/Button/Button";
import {
  Tooltip,
  TooltipContent,
  TooltipProvider,
  TooltipTrigger,
} from "@/components/atoms/Tooltip/BaseTooltip";
import { CronSchedulerDialog } from "../CronSchedulerDialog/CronSchedulerDialog";
import { RunInputDialog } from "../RunInputDialog/RunInputDialog";
import { useScheduleGraph } from "./useScheduleGraph";
import { Clock01Icon } from "@hugeicons/core-free-icons";
import { Icon } from "@/components/atoms/Icon/Icon";

interface Props {
  flowID: string | null;
  // Why the workflow can't be scheduled (its organization's plan has ended),
  // or null.
  blockedReason?: string | null;
  // Schedules the saved workflow as it is, for someone who can't save it.
  isShared?: boolean;
}

export const ScheduleGraph = ({
  flowID,
  blockedReason = null,
  isShared = false,
}: Props) => {
  const {
    openScheduleInputDialog,
    setOpenScheduleInputDialog,
    handleScheduleGraph,
    openCronSchedulerDialog,
    setOpenCronSchedulerDialog,
  } = useScheduleGraph({ isShared });
  const scheduleLabel = "Schedule Workflow";
  return (
    <>
      <TooltipProvider>
        <Tooltip>
          <TooltipTrigger asChild>
            <Button
              variant="outline"
              size="icon"
              aria-label={scheduleLabel}
              withTooltip={false}
              data-id="schedule-graph-button"
              onClick={handleScheduleGraph}
              disabled={!flowID || blockedReason !== null}
            >
              <Icon icon={Clock01Icon} className="size-4" />
            </Button>
          </TooltipTrigger>
          <TooltipContent>
            <p>{scheduleLabel}</p>
          </TooltipContent>
        </Tooltip>
      </TooltipProvider>
      <RunInputDialog
        isOpen={openScheduleInputDialog}
        setIsOpen={setOpenScheduleInputDialog}
        purpose="schedule"
      />
      <CronSchedulerDialog
        open={openCronSchedulerDialog}
        setOpen={setOpenCronSchedulerDialog}
        inputs={{}}
        credentials={{}}
      />
    </>
  );
};
