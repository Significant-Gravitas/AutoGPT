import { Text } from "@/components/atoms/Text/Text";
import { creditsToUsdLabel } from "@/lib/credits";

interface Props {
  name: string;
  /** In credits; null is no limit. */
  weekly: number | null;
  /** The cover's colour, which the text takes a darker shade of. */
  color?: string;
}

/** The weekly budget, on the cover. The server doesn't say yet how much of it
 *  is used, so there is no bar. */
export function TeamBudgetCard({ name, weekly, color }: Props) {
  return (
    <section
      aria-label={`${name} budget`}
      style={
        color
          ? {
              // oxlint-disable-next-line design-system/no-inline-styles -- tinted by the expert's own colour, which is runtime data
              color: `color-mix(in srgb, ${color} 55%, rgb(var(--color-foreground-strong)))`,
            }
          : undefined
      }
      className="order-last mt-4 flex w-full shrink-0 items-center justify-between gap-2 rounded-xl bg-surface/75 px-3.5 py-2.5 shadow-sm ring-1 ring-foreground-base/5 backdrop-blur-md sm:relative sm:order-none sm:col-start-1 sm:row-start-1 sm:m-4 sm:w-64 sm:self-start sm:justify-self-end"
    >
      <Text variant="body" weight="medium" tone="inherit">
        Budget
      </Text>
      <Text variant="body" weight="medium" tone="inherit" tabular>
        {weekly === null ? "No limit" : `${creditsToUsdLabel(weekly)} a week`}
      </Text>
    </section>
  );
}
