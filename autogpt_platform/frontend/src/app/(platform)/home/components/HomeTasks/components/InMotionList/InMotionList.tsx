import { useId } from "react";
import type { HomeMotionTaskView } from "../../types";
import { ProgressMeter } from "../ProgressMeter/ProgressMeter";
import { TaskRow, TaskRowList } from "../TaskRows/TaskRows";

interface Props {
  tasks: HomeMotionTaskView[];
  /** Opens the task's chat at its card. */
  onOpen?: (task: HomeMotionTaskView) => void;
}

/** In motion: one row per task being worked on, with what its Expert is
 *  doing and, when it has steps, how far they have got: beside the words,
 *  or under them, full width, on a phone. */
export function InMotionList({ tasks, onOpen }: Props) {
  const baseId = useId();
  return (
    <TaskRowList>
      {tasks.map((task, index) => {
        const titleId = `${baseId}-${index}`;
        return (
          <TaskRow
            key={task.id}
            expert={task.expert}
            title={task.title}
            line={task.line}
            titleId={titleId}
            endUnder
            onOpen={onOpen && task.sessionId ? () => onOpen(task) : undefined}
            end={
              task.progress ? (
                <ProgressMeter
                  done={task.progress.done}
                  total={task.progress.total}
                  labelledBy={titleId}
                />
              ) : null
            }
          />
        );
      })}
    </TaskRowList>
  );
}
