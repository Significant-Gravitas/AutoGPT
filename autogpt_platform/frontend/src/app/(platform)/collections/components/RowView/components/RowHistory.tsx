import type { RowChange } from "@/app/api/__generated__/models/rowChange";
import { Link } from "@/components/atoms/Link/Link";
import { RelativeTime } from "@/components/atoms/RelativeTime/RelativeTime";
import { Text } from "@/components/atoms/Text/Text";
import type { TableColumn } from "../../CollectionTable/helpers";
import { changeLines, changeSource } from "../helpers";
import { LookedUpNote } from "./LookedUpNote";

interface Props {
  changes: RowChange[];
  columns: TableColumn[];
}

export function RowHistory({ changes, columns }: Props) {
  return (
    <section aria-label="History" className="flex flex-col gap-2">
      <Text variant="body" weight="medium">
        History
      </Text>
      {changes.length ? (
        <ol className="flex flex-col gap-2">
          {changes.map((change) => (
            <li key={change.id} className="flex flex-col gap-0.5">
              {changeLines(change, columns).map((line) => (
                <Text key={line} variant="small" className="break-words">
                  {line}
                </Text>
              ))}
              {change.looked_up ? <LookedUpNote /> : null}
              <Text variant="small" tone="secondary">
                <RelativeTime date={change.at} />
              </Text>
              <SourceLink change={change} />
            </li>
          ))}
        </ol>
      ) : (
        <Text variant="small" tone="secondary">
          No changes yet.
        </Text>
      )}
    </section>
  );
}

function SourceLink({ change }: { change: RowChange }) {
  const source = changeSource(change);
  return source ? <Link href={source.href}>{source.label}</Link> : null;
}
