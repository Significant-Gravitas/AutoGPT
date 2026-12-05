import { Button } from "@/components/atoms/Button/Button";
import { Text } from "@/components/atoms/Text/Text";
import { Collapsible } from "@/components/molecules/Collapsible/Collapsible";
import { cn } from "@/lib/utils";
import {
  stepsSummary,
  type ExpertTaskPerson,
  type ExpertTaskStep,
} from "../../helpers";
import { StepRow } from "./StepRow";
import { useStepList } from "./useStepList";

interface Props {
  expert: ExpertTaskPerson | null;
  steps: ExpertTaskStep[];
  defaultOpen: boolean;
}

/** "Max's to-do list: 3 of 4 done", opening to the list itself. */
export function StepList({ expert, steps, defaultOpen }: Props) {
  const list = useStepList({ steps, defaultOpen });

  if (steps.length === 0) {
    return (
      <div className="border-t border-separator pt-3">
        <Text variant="body" tone="muted">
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
        onOpenChange={list.setIsOpen}
        triggerClassName="justify-start"
        trigger={
          <Text as="span" variant="body" weight="medium" tone="secondary">
            {stepsSummary(expert, steps)}
          </Text>
        }
      >
        {hiddenBefore > 0 ? (
          <Text variant="small" tone="muted" className="mb-2">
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
              reduceMotion={list.reduceMotion}
            />
          ))}
        </ul>
        {hiddenBefore > 0 || hiddenAfter > 0 ? (
          <div className="mt-2 flex flex-wrap items-center gap-x-3 gap-y-1">
            {hiddenAfter > 0 ? (
              <Text as="span" variant="small" tone="muted">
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
