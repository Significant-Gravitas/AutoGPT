import type { StatsBlock } from "@/app/api/__generated__/models/statsBlock";
import { Text } from "@/components/atoms/Text/Text";
import { cn } from "@/lib/utils";
import NextLink from "next/link";
import { type BlockTone, TEXT_TONE } from "../helpers";

// A faint wash of the tone's colour from the top corner, so a good or bad
// number reads before it is read.
const TILE_TINT: Record<BlockTone, string> = {
  neutral: "from-surface-muted",
  positive: "from-success-surface",
  negative: "from-error-surface",
  warning: "from-warning-surface",
};

interface Props {
  block: StatsBlock;
  /** Per number, the page listing the rows it counts. */
  hrefs?: (string | null)[];
}

export function StatsBlockView({ block, hrefs }: Props) {
  return (
    <dl className="grid grid-cols-2 gap-3 sm:grid-cols-4">
      {block.items.map((item, index) => {
        const tone = item.tone ?? "neutral";
        const href = hrefs?.[index];
        const value = (
          <Text variant="h3" tabular className="break-words">
            {item.value}
          </Text>
        );
        return (
          <div
            key={index}
            className={cn(
              "flex min-w-0 flex-col gap-1 rounded-2xl bg-gradient-to-br to-surface p-4 smooth-shadow-ring-sm",
              TILE_TINT[tone],
            )}
          >
            <dt>
              <Text
                variant="small"
                weight="medium"
                tone="secondary"
                className="break-words"
              >
                {item.label}
              </Text>
            </dt>
            <dd className="flex flex-col gap-0.5">
              {href ? (
                <NextLink
                  href={href}
                  aria-label={`See the rows behind ${item.label}`}
                  className="w-fit rounded-sm hover:underline focus-visible:ring-2 focus-visible:ring-focus focus-visible:outline-none"
                >
                  {value}
                </NextLink>
              ) : (
                value
              )}
              {item.change ? (
                <Text
                  variant="small"
                  weight="medium"
                  tone={TEXT_TONE[tone]}
                  tabular
                >
                  {item.change}
                </Text>
              ) : null}
            </dd>
          </div>
        );
      })}
    </dl>
  );
}
