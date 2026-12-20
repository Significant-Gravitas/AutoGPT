import { CollectionActivity } from "@/app/(platform)/collections/components/CollectionActivity/CollectionActivity";
import { CollectionBoard } from "@/app/(platform)/collections/components/CollectionBoard/CollectionBoard";
import { CollectionCards } from "@/app/(platform)/collections/components/CollectionCards/CollectionCards";
import { CollectionTable } from "@/app/(platform)/collections/components/CollectionTable/CollectionTable";
import { ChartBlockView } from "@/app/(platform)/copilot/components/RenderUI/components/ChartBlockView";
import { StatsBlockView } from "@/app/(platform)/copilot/components/RenderUI/components/StatsBlockView";
import type { PageCollectionActivity } from "@/app/api/__generated__/models/pageCollectionActivity";
import type { PageCollectionBoard } from "@/app/api/__generated__/models/pageCollectionBoard";
import type { PageCollectionCards } from "@/app/api/__generated__/models/pageCollectionCards";
import type { PageCollectionChart } from "@/app/api/__generated__/models/pageCollectionChart";
import type { PageCollectionNumbers } from "@/app/api/__generated__/models/pageCollectionNumbers";
import type { PageCollectionTable } from "@/app/api/__generated__/models/pageCollectionTable";
import type { PausedRule } from "@/app/api/__generated__/models/pausedRule";
import { Link } from "@/components/atoms/Link/Link";
import { Text } from "@/components/atoms/Text/Text";
import { Alert, AlertDescription } from "@/components/molecules/Alert/Alert";
import { RecomputingNote } from "@/app/(platform)/collections/components/RecomputingNote";
import { rowsHref } from "@/app/(platform)/collections/rowsHref";
import type { Condition } from "@/app/api/__generated__/models/condition";
import type { PageLive } from "../Page";

interface Props {
  section:
    | PageCollectionTable
    | PageCollectionNumbers
    | PageCollectionBoard
    | PageCollectionCards
    | PageCollectionChart
    | PageCollectionActivity;
  /** Absent in a chat preview, where nothing is written or run. */
  live?: PageLive;
}

export function CollectionSection({ section, live }: Props) {
  const paused = section.paused_rules ?? [];
  return (
    <div className="flex flex-col gap-2">
      {paused.map((rule) => (
        <PausedRuleNotice
          key={rule.name}
          rule={rule}
          collectionID={section.collection_id}
        />
      ))}
      {section.recomputing ? <RecomputingNote /> : null}
      <SectionBody section={section} live={live} />
    </div>
  );
}

function PausedRuleNotice({
  rule,
  collectionID,
}: {
  rule: PausedRule;
  collectionID: string;
}) {
  return (
    <Alert variant="warning">
      <AlertDescription>
        The rule &ldquo;{rule.name}&rdquo; paused itself: {rule.reason}.{" "}
        <Link href={`/collections/${collectionID}`}>Switch it on again</Link>{" "}
        when you&rsquo;re ready.
      </AlertDescription>
    </Alert>
  );
}

function SectionBody({ section, live }: Props) {
  const onRunStarted = live?.onRunStarted;
  // Only a live page links a number to its rows; a chat preview shows them.
  function hrefs(drills: (Condition[] | null)[] | undefined) {
    if (!live) return undefined;
    return (drills ?? []).map((drill) =>
      drill ? rowsHref(section.collection_id, drill) : null,
    );
  }
  switch (section.kind) {
    case "collection_numbers":
      return (
        <StatsBlockView block={section.block} hrefs={hrefs(section.drills)} />
      );
    case "collection_chart":
      return section.block ? (
        <ChartBlockView block={section.block} hrefs={hrefs(section.drills)} />
      ) : (
        <Text variant="body" tone="secondary">
          Nothing to chart yet.
        </Text>
      );
    case "collection_activity":
      return <CollectionActivity section={section} canOpen={Boolean(live)} />;
    case "collection_board":
      return (
        <CollectionBoard
          section={section}
          canEdit={Boolean(live)}
          canOpen={Boolean(live)}
          onRunStarted={onRunStarted}
        />
      );
    case "collection_cards":
      return (
        <CollectionCards
          section={section}
          canRun={Boolean(live)}
          onRunStarted={onRunStarted}
        />
      );
    case "collection_table":
      return (
        <div className="flex flex-col gap-2">
          {/* Sections are keyed by position, so a moved one must not keep another's draft. */}
          <CollectionTable
            key={section.collection_id}
            collectionID={section.collection_id}
            columns={section.columns}
            rows={section.rows}
            total={section.total}
            nextCursor={section.next_cursor ?? null}
            waiting={section.waiting ?? 0}
            filter={section.filter ?? []}
            sort={section.sort ?? null}
            readOnly={section.read_only || !live}
            buttons={section.buttons ?? []}
            onRunStarted={onRunStarted}
          />
          {section.dropped_columns?.length ? (
            <Text variant="small" tone="secondary">
              No longer in the collection: {section.dropped_columns.join(", ")}
            </Text>
          ) : null}
        </div>
      );
  }
}
