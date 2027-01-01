import { Button } from "@/components/atoms/Button/Button";
import {
  Tooltip,
  TooltipContent,
  TooltipProvider,
  TooltipTrigger,
} from "@/components/atoms/Tooltip/BaseTooltip";
import { CronSchedulerDialog } from "../CronSchedulerDialog/CronSchedulerDialog";
import { OffFrame } from "../OffFrame";
import { RunInputDialog } from "../RunInputDialog/RunInputDialog";
import { useScheduleGraph } from "./useScheduleGraph";
import { Clock01Icon } from "@hugeicons/core-free-icons";
import { Icon } from "@/components/atoms/Icon/Icon";

interface Props {
  flowID: string | null;
  // Why the workflow can't be scheduled (its organization's plan has ended),
  // or null.
  blockedReason?: string | null;
}

export const ScheduleGraph = ({ flowID, blockedReason = null }: Props) => {
  const {
    openScheduleInputDialog,
    setOpenScheduleInputDialog,
    handleScheduleGraph,
    openCronSchedulerDialog,
    setOpenCronSchedulerDialog,
  } = useScheduleGraph();
  const scheduleLabel = "Schedule Workflow";
  return (
    <>
      <TooltipProvider>
        <Tooltip>
          <TooltipTrigger asChild>
            <OffFrame isOff={blockedReason !== null}>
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
            </OffFrame>
          </TooltipTrigger>
          <TooltipContent>
            <p>{blockedReason ?? scheduleLabel}</p>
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
