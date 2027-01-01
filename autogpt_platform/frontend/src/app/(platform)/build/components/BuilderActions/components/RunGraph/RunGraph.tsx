import { useGraphStore } from "@/app/(platform)/build/stores/graphStore";
import { Button } from "@/components/atoms/Button/Button";
import {
  Tooltip,
  TooltipContent,
  TooltipTrigger,
} from "@/components/atoms/Tooltip/BaseTooltip";
import { useShallow } from "zustand/react/shallow";
import { OffFrame } from "../OffFrame";
import { RunInputDialog } from "../RunInputDialog/RunInputDialog";
import { useRunGraph } from "./useRunGraph";
import { cn } from "@/lib/utils";
import {
  FlaskConicalIcon,
  Loading03Icon,
  PlayIcon,
  StopIcon,
} from "@hugeicons/core-free-icons";
import { Icon } from "@/components/atoms/Icon/Icon";

interface Props {
  flowID: string | null;
  // Why the workflow can't run (its organization's plan has ended), or null.
  // A run already going can still be stopped.
  blockedReason?: string | null;
  // Runs the saved workflow as it is, for someone who can't save it.
  isShared?: boolean;
  // Whether it's known who the person is and whether the plan has ended. A
  // link that opens the run dialog waits for it.
  isSettled?: boolean;
}

export const RunGraph = ({
  flowID,
  blockedReason = null,
  isShared = false,
  isSettled = true,
}: Props) => {
  const isGraphRunning = useGraphStore(
    useShallow((state) => state.isGraphRunning),
  );
  const isBlocked = blockedReason !== null && !isGraphRunning;
  const {
    handleRunGraph,
    handleStopGraph,
    openRunInputDialog,
    setOpenRunInputDialog,
    isExecutingGraph,
    isTerminatingGraph,
    isSaving,
    runTarget,
  } = useRunGraph({
    isShared,
    isSettled,
    // Even while a run is still going: what stays on then is Stop.
    isBlocked: blockedReason !== null,
  });

  const isLoading = isExecutingGraph || isTerminatingGraph || isSaving;
  const simulateLabel = "Simulate workflow";
  const runLabel = isLoading
    ? "Processing..."
    : isGraphRunning
      ? "Stop workflow"
      : "Run workflow";

  // Determine which icon to show with proper animation
  const renderIcon = () => {
    const iconClass = cn("size-4", !isLoading && "group-hover:scale-110");

    if (isLoading) {
      return <Icon icon={Loading03Icon} spin className={iconClass} />;
    }

    if (isGraphRunning) {
      return <Icon icon={StopIcon} motion="transform" className={iconClass} />;
    }

    return <Icon icon={PlayIcon} motion="transform" className={iconClass} />;
  };

  return (
    <>
      {/* Simulate button — dry-run, no credentials or credits needed */}
      {!isGraphRunning && (
        <Tooltip>
          <TooltipTrigger asChild>
            <OffFrame isOff={isBlocked}>
              <Button
                size="icon"
                variant="ghost"
                tone="quiet-warning"
                aria-label={simulateLabel}
                withTooltip={false}
                data-id="simulate-graph-button"
                onClick={() => void handleRunGraph({ dryRun: true })}
                disabled={!flowID || isLoading || isBlocked}
                className="group"
              >
                <Icon
                  icon={FlaskConicalIcon}
                  motion="transform"
                  className="size-4 group-hover:scale-110"
                />
              </Button>
            </OffFrame>
          </TooltipTrigger>
          <TooltipContent>
            {isBlocked
              ? blockedReason
              : `${simulateLabel} (no real execution — LLM-generated outputs)`}
          </TooltipContent>
        </Tooltip>
      )}

      {/* Run / Stop button */}
      <Tooltip>
        <TooltipTrigger asChild>
          <OffFrame isOff={isBlocked}>
            <Button
              size="icon"
              variant={isGraphRunning ? "destructive" : "primary"}
              aria-label={runLabel}
              withTooltip={false}
              data-id={
                isGraphRunning ? "stop-graph-button" : "run-graph-button"
              }
              onClick={
                isGraphRunning ? handleStopGraph : () => void handleRunGraph()
              }
              disabled={!flowID || isLoading || isBlocked}
              className="group"
            >
              {renderIcon()}
            </Button>
          </OffFrame>
        </TooltipTrigger>
        <TooltipContent>{isBlocked ? blockedReason : runLabel}</TooltipContent>
      </Tooltip>
      <RunInputDialog
        isOpen={openRunInputDialog}
        setIsOpen={setOpenRunInputDialog}
        purpose="run"
        graphID={runTarget?.graphID}
        graphVersion={runTarget?.graphVersion}
      />
    </>
  );
};
