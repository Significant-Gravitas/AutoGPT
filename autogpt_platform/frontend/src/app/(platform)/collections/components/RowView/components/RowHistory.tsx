import type { RowChange } from "@/app/api/__generated__/models/rowChange";
import { Link } from "@/components/atoms/Link/Link";
import { RelativeTime } from "@/components/atoms/RelativeTime/RelativeTime";
import { Text } from "@/components/atoms/Text/Text";
import type { TableColumn } from "../../CollectionTable/helpers";
import { changeLines } from "../helpers";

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
              <Text variant="small" tone="secondary">
                <RelativeTime date={change.at} />
              </Text>
              {change.ran ? (
                <Link
                  href={`/library/agents/${change.ran.library_agent_id}?activeTab=runs&activeItem=${change.ran.run_id}`}
                >
                  See the run
                </Link>
              ) : null}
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
