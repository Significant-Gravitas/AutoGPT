import { Button } from "@/components/atoms/Button/Button";
import { Text } from "@/components/atoms/Text/Text";
import { Collapsible } from "@/components/molecules/Collapsible/Collapsible";
import { cn } from "@/lib/utils";
import {
  stepsSummary,
  type ExpertTaskPerson,
  type ExpertTaskStatus,
  type ExpertTaskStep,
} from "../../helpers";
import { StepRow } from "./StepRow";
import { useStepList } from "./useStepList";

interface Props {
  expert: ExpertTaskPerson | null;
  steps: ExpertTaskStep[];
  status?: ExpertTaskStatus;
  /** No turn runs: the step in progress is drawn still. */
  still?: boolean;
  defaultOpen: boolean;
}

/** "Max's to-do list: 3 of 4 done", opening to the list itself. */
export function StepList({
  expert,
  steps,
  status,
  still = false,
  defaultOpen,
}: Props) {
  const list = useStepList({ steps, status, defaultOpen });

  if (steps.length === 0) {
    // Only work under way can be waiting for its list; a card that needs
    // the person, a closed one and a repeat between runs have none to show.
    if (status !== "working") return null;
    return (
      <div className="border-t border-separator pt-3">
        <Text variant="body" tone="secondary">
          No to-do list yet.
        </Text>
      </div>
    );
  }

  const { visible, hiddenBefore, hiddenAfter } = list.window;
  return (
    <div className="border-t border-separator pt-3">
      <Collapsible
        open={list.isOpen}
        onOpenChange={list.toggle}
        triggerClassName="justify-start"
        trigger={
          <Text as="span" variant="body" weight="medium" tone="secondary">
            {stepsSummary(expert, steps)}
          </Text>
        }
      >
        {hiddenBefore > 0 ? (
          <Text variant="small" tone="secondary" className="mb-2">
            {hiddenBefore} earlier {hiddenBefore === 1 ? "step" : "steps"}
          </Text>
        ) : null}
        <ul
          className={cn(
            "flex flex-col gap-2",
            list.scrolls && "max-h-80 overflow-y-auto pr-1",
          )}
          tabIndex={list.scrolls ? 0 : undefined}
          aria-label={list.scrolls ? "All steps" : undefined}
        >
          {visible.map(({ step, index }) => (
            <StepRow
              key={`${index}-${step.name}`}
              step={step}
              still={still}
              reduceMotion={list.reduceMotion}
            />
          ))}
        </ul>
        {hiddenBefore > 0 || hiddenAfter > 0 ? (
          <div className="mt-2 flex flex-wrap items-center gap-x-3 gap-y-1">
            {hiddenAfter > 0 ? (
              <Text as="span" variant="small" tone="secondary">
                {hiddenAfter} more {hiddenAfter === 1 ? "step" : "steps"}
              </Text>
            ) : null}
            <Button variant="link" size="inline" onClick={list.showAllSteps}>
              Show all {steps.length} steps
            </Button>
          </div>
        ) : null}
      </Collapsible>
    </div>
  );
}
