import { Progress } from "@/components/atoms/Progress/Progress";
import { Text } from "@/components/atoms/Text/Text";
import { stepProgress } from "./helpers";

interface Props {
  done: number;
  total: number;
  /** The element that names what the meter measures: the task's title. */
  labelledBy: string;
}

/** A quiet meter at the end of a row: a 4px bar in the separator grey with
 *  the action fill up to the steps done, and "2 of 5 done" under it in
 *  muted tabular numbers, as the chat's card and chip count the task.
 *  Below 580 px of Home's width it fills its place under the words. */
export function ProgressMeter({ done, total, labelledBy }: Props) {
  const { count, label } = stepProgress(done, total);
  return (
    <div className="flex w-full shrink-0 flex-col items-start gap-1.5 @min-[580px]:w-28 @min-[580px]:items-end">
      <Progress
        role="progressbar"
        aria-labelledby={labelledBy}
        aria-valuemin={0}
        aria-valuemax={total}
        aria-valuenow={count}
        aria-valuetext={label}
        value={count}
        max={total}
        track="separator"
        motion="still"
        className="h-1"
      />
      <Text as="span" variant="small" tone="muted" tabular aria-hidden>
        {label}
      </Text>
    </div>
  );
}
