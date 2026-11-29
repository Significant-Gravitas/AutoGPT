"use client";

import type { PageCollectionActivity } from "@/app/api/__generated__/models/pageCollectionActivity";
import { Button } from "@/components/atoms/Button/Button";
import { RelativeTime } from "@/components/atoms/RelativeTime/RelativeTime";
import { Text } from "@/components/atoms/Text/Text";
import { RowSheet } from "../RowSheet/RowSheet";
import { useRowSheet } from "../RowSheet/useRowSheet";
import { changeLines } from "../RowView/helpers";

interface Props {
  section: PageCollectionActivity;
  /** False in a chat preview, where a row cannot be opened. */
  canOpen: boolean;
}

/** The newest changes across one collection, each opening its row. */
export function CollectionActivity({ section, canOpen }: Props) {
  const sheet = useRowSheet();
  if (!section.changes.length) {
    return (
      <Text variant="body" tone="secondary">
        Nothing has changed yet.
      </Text>
    );
  }
  return (
    <>
      <ol className="flex flex-col divide-y divide-separator rounded-xl bg-surface smooth-shadow-ring-sm">
        {section.changes.map((change) => {
          const rowID = change.row_id;
          return (
            <li key={change.id} className="flex flex-col gap-0.5 px-4 py-2.5">
              {canOpen && rowID ? (
                <Button
                  size="inline"
                  variant="link"
                  className="self-start break-words"
                  onClick={() => sheet.open(section.collection_id, rowID)}
                >
                  {change.row_title}
                </Button>
              ) : (
                <Text variant="body" weight="medium" className="break-words">
                  {change.row_title}
                </Text>
              )}
              {changeLines(change, section.columns).map((line) => (
                <Text key={line} variant="small" className="break-words">
                  {line}
                </Text>
              ))}
              <Text variant="small" tone="secondary">
                <RelativeTime date={change.at} />
              </Text>
            </li>
          );
        })}
      </ol>
      {canOpen ? <RowSheet sheet={sheet} /> : null}
    </>
  );
}
