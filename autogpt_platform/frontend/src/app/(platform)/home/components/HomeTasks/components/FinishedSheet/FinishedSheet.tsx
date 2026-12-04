import {
  Sheet,
  SheetContent,
  SheetDescription,
  SheetTitle,
} from "@/components/molecules/Sheet/Sheet";
import { Text } from "@/components/atoms/Text/Text";
import type { HomeFinishedTaskView } from "../../types";
import { SheetRow } from "../SheetParts/SheetRow";

interface Props {
  isOpen: boolean;
  onOpenChange: (open: boolean) => void;
  finished: HomeFinishedTaskView[];
  onOpenTask?: (task: HomeFinishedTaskView) => void;
}

/** Finished work, one click from Home: each task's result line and day. */
export function FinishedSheet({
  isOpen,
  onOpenChange,
  finished,
  onOpenTask,
}: Props) {
  return (
    <Sheet open={isOpen} onOpenChange={onOpenChange}>
      <SheetContent className="flex w-full flex-col sm:max-w-[28.75rem]">
        <div className="pr-8">
          <SheetTitle>Finished this week</SheetTitle>
          <SheetDescription className="sr-only">
            Tasks your team finished this week
          </SheetDescription>
        </div>
        <div className="-mx-2 flex min-h-0 flex-1 flex-col divide-y divide-separator overflow-y-auto px-1">
          {finished.length ? (
            finished.map((task) => (
              <SheetRow
                key={task.id}
                expert={task.expert}
                title={task.title}
                line={task.line}
                end={task.when}
                onOpen={onOpenTask ? () => onOpenTask(task) : undefined}
              />
            ))
          ) : (
            <Text variant="body-md" tone="secondary" className="mx-1 my-2">
              Nothing finished this week yet.
            </Text>
          )}
        </div>
      </SheetContent>
    </Sheet>
  );
}
