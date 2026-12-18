import type { RowChange } from "@/app/api/__generated__/models/rowChange";
import { Button } from "@/components/atoms/Button/Button";
import { Link } from "@/components/atoms/Link/Link";
import { RelativeTime } from "@/components/atoms/RelativeTime/RelativeTime";
import { Select } from "@/components/atoms/Select/Select";
import { Text } from "@/components/atoms/Text/Text";
import { ErrorCard } from "@/components/molecules/ErrorCard/ErrorCard";
import type { TableColumn } from "../../../components/CollectionTable/helpers";
import {
  changeLines,
  changeSource,
  rowHref,
} from "../../../components/RowView/helpers";
import { LookedUpNote } from "../../../components/RowView/components/LookedUpNote";
import { EVERYONE, useHistoryPanel } from "./useHistoryPanel";

interface Props {
  collectionID: string;
  columns: TableColumn[];
}

/** Every change to the collection, newest first, with put back and restore. */
export function HistoryPanel({ collectionID, columns }: Props) {
  const panel = useHistoryPanel(collectionID);
  const shownFor = panel.names[panel.writer];
  return (
    <section aria-label="History" className="flex flex-col gap-2">
      <div className="flex flex-wrap items-end justify-between gap-3">
        <div className="flex flex-col gap-0.5">
          <Text variant="body" weight="medium" as="h2">
            History
          </Text>
          <Text variant="small" tone="secondary">
            What you, Otto, your experts and your workflows changed or deleted.
            Put a change back while its values are still there.
          </Text>
        </div>
        <Select
          id="collection-history-writer"
          label="Changes by"
          hideLabel
          size="small"
          wrapperClassName="w-48"
          value={panel.writer}
          onValueChange={panel.setWriter}
          options={[
            { value: EVERYONE, label: "Everyone" },
            ...panel.writers.map((w) => ({ value: w.writer, label: w.label })),
          ]}
        />
      </div>
      {panel.loadError !== null ? (
        <ErrorCard
          context="this collection's history"
          httpError={{ message: panel.loadError }}
          onRetry={panel.retry}
        />
      ) : null}
      {!panel.isLoading &&
      panel.loadError === null &&
      panel.changes.length === 0 ? (
        <Text variant="small" tone="secondary">
          {shownFor
            ? `Nothing from ${shownFor} yet.`
            : "Nothing has changed yet."}
        </Text>
      ) : null}
      {panel.changes.length ? (
        <ol className="flex flex-col divide-y divide-separator rounded-xl bg-surface smooth-shadow-ring-sm">
          {panel.changes.map((change) => (
            <HistoryItem
              key={change.id}
              change={change}
              collectionID={collectionID}
              columns={columns}
              who={panel.names[change.writer]}
              disabled={panel.takeBack.isBusy}
              onPutBack={() => panel.takeBack.putBackChange(change.id)}
              onRestore={() =>
                change.row_id && panel.takeBack.restoreRow(change.row_id)
              }
            />
          ))}
        </ol>
      ) : null}
      {panel.hasMore ? (
        <Button
          variant="outline"
          size="small"
          className="self-start"
          loading={panel.isLoadingMore}
          onClick={panel.loadMore}
        >
          Show older changes
        </Button>
      ) : null}
    </section>
  );
}

interface ItemProps {
  change: RowChange;
  collectionID: string;
  columns: TableColumn[];
  who: string | undefined;
  disabled: boolean;
  onPutBack(): void;
  onRestore(): void;
}

function HistoryItem({
  change,
  collectionID,
  columns,
  who,
  disabled,
  onPutBack,
  onRestore,
}: ItemProps) {
  const source = changeSource(change);
  return (
    <li className="flex flex-col gap-0.5 px-4 py-2.5">
      {change.row_id && !change.row_gone ? (
        <Link
          href={rowHref(collectionID, change.row_id)}
          className="self-start"
        >
          {change.row_title}
        </Link>
      ) : (
        <Text variant="body-sm" weight="medium" className="break-words">
          {change.row_title}
        </Text>
      )}
      {changeLines(change, columns, who).map((line) => (
        <Text key={line} variant="small" className="break-words">
          {line}
        </Text>
      ))}
      {change.looked_up ? <LookedUpNote /> : null}
      <div className="flex flex-wrap items-center gap-3">
        <Text variant="small" tone="secondary">
          <RelativeTime date={change.at} />
        </Text>
        {source ? <Link href={source.href}>{source.label}</Link> : null}
        {change.can_put_back?.length ? (
          <Button
            size="inline"
            variant="link"
            disabled={disabled}
            onClick={onPutBack}
          >
            Put it back
          </Button>
        ) : null}
        {change.restorable ? (
          <Button
            size="inline"
            variant="link"
            disabled={disabled}
            onClick={onRestore}
          >
            Restore
          </Button>
        ) : null}
      </div>
    </li>
  );
}
