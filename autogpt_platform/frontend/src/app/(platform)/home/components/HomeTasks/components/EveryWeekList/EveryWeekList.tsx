import { useId } from "react";
import { Text } from "@/components/atoms/Text/Text";
import type { HomeScheduledTaskView } from "../../types";
import { TaskRow, TaskRowList } from "../TaskRows/TaskRows";
import { weekLine } from "./helpers";

interface Props {
  tasks: HomeScheduledTaskView[];
  /** Opens the task's chat at its card. */
  onOpen?: (task: HomeScheduledTaskView) => void;
}

/** Every week: the tasks that run on a schedule, as In motion's rows, with
 *  the day and time of the next run in grey at the end. */
export function EveryWeekList({ tasks, onOpen }: Props) {
  const baseId = useId();
  return (
    <TaskRowList>
      {tasks.map((task, index) => (
        <TaskRow
          key={task.id}
          expert={task.expert}
          title={task.title}
          line={weekLine(task)}
          titleId={`${baseId}-${index}`}
          onOpen={onOpen ? () => onOpen(task) : undefined}
          end={
            task.nextRun ? (
              <Text
                as="span"
                variant="body-sm"
                tone="secondary"
                tabular
                className="shrink-0 whitespace-nowrap"
              >
                {task.nextRun}
              </Text>
            ) : null
          }
        />
      ))}
    </TaskRowList>
  );
}
