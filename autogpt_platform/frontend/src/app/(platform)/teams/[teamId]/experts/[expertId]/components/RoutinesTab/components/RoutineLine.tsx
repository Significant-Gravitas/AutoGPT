import { Text } from "@/components/atoms/Text/Text";

import type { ShownRoutine } from "../useRoutinesTab";

interface Props {
  shown: ShownRoutine;
}

/** A routine's name, and under it when it runs and who is responsible. */
export function RoutineLine({ shown: { routine, words } }: Props) {
  return (
    <span className="flex min-w-0 flex-1 flex-col">
      <Text
        as="span"
        variant="body"
        weight="medium"
        tone="primary"
        className="truncate"
      >
        {routine.title}
      </Text>
      <Text as="span" variant="small" tone="secondary">
        {words.times}
        {words.note ? (
          <>
            {" · "}
            <Text
              as="span"
              variant="small"
              tone={words.isStopped ? "warning" : "inherit"}
            >
              {words.note}
            </Text>
          </>
        ) : null}
      </Text>
    </span>
  );
}

/** Whether it is on, in a word. */
export function RoutineState({ shown: { routine, words } }: Props) {
  return (
    <Text
      as="span"
      variant="small"
      weight="medium"
      tone={words.isStopped ? "warning" : routine.enabled ? "primary" : "muted"}
      className="shrink-0"
    >
      {words.state}
    </Text>
  );
}
