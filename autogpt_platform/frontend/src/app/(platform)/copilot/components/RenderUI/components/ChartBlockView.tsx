import type { ChartBlock } from "@/app/api/__generated__/models/chartBlock";
import { Skeleton } from "@/components/atoms/Skeleton/Skeleton";
import { Text } from "@/components/atoms/Text/Text";
import dynamic from "next/dynamic";
import NextLink from "next/link";
import { CHART_LEGEND_CLASSES, getChartSummary } from "../helpers";
import { BlockCard } from "./BlockCard";

const ChartCanvas = dynamic(
  () => import("./ChartCanvas").then((module) => module.ChartCanvas),
  { ssr: false, loading: () => <Skeleton className="h-full w-full" /> },
);

interface Props {
  block: ChartBlock;
  /** Per point, the page listing the rows it counts. */
  hrefs?: (string | null)[];
}

export function ChartBlockView({ block, hrefs }: Props) {
  return (
    <BlockCard title={block.title}>
      {block.series.length > 1 ? (
        <ul className="mb-2 flex flex-wrap items-center gap-x-4 gap-y-1">
          {block.series.map((series, index) => (
            <li key={index} className="flex items-center gap-1.5">
              <span
                aria-hidden
                className={`size-2.5 rounded-sm ${CHART_LEGEND_CLASSES[index]}`}
              />
              <Text variant="small" tone="secondary">
                {series.name}
              </Text>
            </li>
          ))}
        </ul>
      ) : null}
      <div
        role="img"
        aria-label={getChartSummary(block)}
        className="h-44 w-full"
      >
        <ChartCanvas block={block} hrefs={hrefs} />
      </div>
      {hrefs?.some(Boolean) ? <PointLinks block={block} hrefs={hrefs} /> : null}
    </BlockCard>
  );
}

/** The bars' links for a keyboard or a screen reader; shown once focused. */
function PointLinks({
  block,
  hrefs,
}: {
  block: ChartBlock;
  hrefs: (string | null)[];
}) {
  return (
    <ul className="sr-only flex flex-wrap gap-x-3 focus-within:not-sr-only">
      {block.x_labels.map((label, index) => {
        const href = hrefs[index];
        return href ? (
          <li key={index}>
            <NextLink
              href={href}
              className="rounded-sm focus-visible:ring-2 focus-visible:ring-focus focus-visible:outline-none"
            >
              <Text variant="small" tone="secondary">
                See the rows behind the {label}{" "}
                {block.kind === "bar" ? "bar" : "point"}
              </Text>
            </NextLink>
          </li>
        ) : null;
      })}
    </ul>
  );
}
