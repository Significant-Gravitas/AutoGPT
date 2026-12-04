import { useId } from "react";
import {
  hasTaskActions,
  isOpenStatus,
  opensStepsByDefault,
  personName,
  showsNextStep,
  type ExpertTaskNextStep,
  type ExpertTaskPerson,
  type ExpertTaskStatus,
} from "./helpers";

interface Args {
  status: ExpertTaskStatus;
  expert: ExpertTaskPerson | null;
  stepCount: number;
  currentLine?: string | null;
  hasAsk: boolean;
  nextStep?: ExpertTaskNextStep | null;
  teammates: ExpertTaskPerson[];
  defaultStepsOpen?: boolean;
  onReassign?: (expertId: string) => void;
  onStopTracking?: () => void;
}

export function useExpertTaskCard(args: Args) {
  const titleId = useId();
  const { status, currentLine } = args;
  const isRunning = status === "asked" || status === "working";

  return {
    titleId,
    expertName: personName(args.expert),
    showMenu:
      isOpenStatus(status) &&
      hasTaskActions(args.teammates, args.onReassign, args.onStopTracking),
    liveLine:
      currentLine && (isRunning || (status === "needs_you" && !args.hasAsk))
        ? currentLine
        : null,
    showLeaveLine: isRunning,
    showAsk: status === "needs_you" && args.hasAsk,
    showNextStep: showsNextStep(status, args.nextStep),
    stepsOpenByDefault:
      args.defaultStepsOpen ?? opensStepsByDefault(status, args.stepCount),
  };
}
