import { Button } from "@/components/atoms/Button/Button";
import { Skeleton } from "@/components/atoms/Skeleton/Skeleton";
import { Text } from "@/components/atoms/Text/Text";

import { describeRun } from "../helpers";
import type { RunsTabState } from "../useRunsTab";

/** In the place of the run that the address names, when it can't be shown. Never
 *  another run instead. */
export function RunNotice({ tab }: { tab: RunsTabState }) {
  const { sought } = tab;
  if (sought === null) return null;
  if (sought === "looking") {
    return <Skeleton className="h-60 w-full rounded-2xl" />;
  }
  if (typeof sought === "object") {
    return (
      <div className="flex flex-col gap-1">
        <Text as="h2" variant="h5" className="break-words">
          {sought.title}
        </Text>
        <Text variant="small" tone="secondary">
          {describeRun(sought)}
        </Text>
      </div>
    );
  }
  const { words, button, onPress } = {
    gone: {
      words: "This run isn't here any more.",
      button: null,
      onPress: undefined,
    },
    further: {
      words: `This run isn't among the latest ${tab.runs?.length}.`,
      button: "Show older runs",
      onPress: tab.showOlder,
    },
    failed: {
      words: "Couldn't load this run.",
      button: "Try again",
      onPress: tab.retry,
    },
  }[sought];
  return (
    <div role="status" className="flex flex-wrap items-center gap-3">
      <Text variant="body" tone="muted">
        {words}
      </Text>
      {button ? (
        <Button variant="secondary" size="small" onClick={onPress}>
          {button}
        </Button>
      ) : null}
    </div>
  );
}
