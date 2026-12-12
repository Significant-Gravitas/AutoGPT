"use client";

import type { RunWrite } from "@/app/api/__generated__/models/runWrite";
import { Button } from "@/components/atoms/Button/Button";
import { Link } from "@/components/atoms/Link/Link";
import { Text } from "@/components/atoms/Text/Text";
import { Dialog } from "@/components/molecules/Dialog/Dialog";
import { Flag, useGetFlag } from "@/services/feature-flags/use-get-flag";
import { rowHref } from "../RowView/helpers";
import { didLine } from "./helpers";
import { useRunCollectionRows } from "./useRunCollectionRows";

interface Props {
  runID: string;
}

/** The collection rows a run added, changed or deleted, with undo. */
export function RunCollectionRows({ runID }: Props) {
  const isOn = useGetFlag(Flag.COLLECTIONS);
  const card = useRunCollectionRows(runID, isOn);
  const writes = card.writes;
  if (!isOn || !writes || writes.total === 0) return null;
  const more = writes.total - writes.rows.length;
  return (
    <section
      aria-label="Collection rows this run wrote"
      className="flex flex-col gap-2 rounded-xl border border-border-base bg-surface p-4"
    >
      <div className="flex flex-wrap items-center justify-between gap-3">
        <Text variant="body" weight="medium" as="h3">
          Collection rows this run wrote
        </Text>
        <Button
          size="small"
          variant="outline"
          disabled={writes.undoable === 0}
          onClick={() => card.setConfirming(true)}
        >
          Undo this run
        </Button>
      </div>
      <ul className="flex flex-col gap-1">
        {writes.rows.map((write) => (
          <WriteItem
            key={`${write.collection_id}:${write.row_id}`}
            write={write}
          />
        ))}
      </ul>
      {more > 0 ? (
        <Text variant="small" tone="secondary">
          And {more.toLocaleString("en-US")} more.
        </Text>
      ) : null}
      <Dialog
        controlled={{ isOpen: card.confirming, set: card.setConfirming }}
        styling={{ maxWidth: "28rem" }}
        title="Undo what this run wrote?"
      >
        <Dialog.Content>
          <div className="flex flex-col gap-3">
            <Text variant="body">
              {writes.undoable.toLocaleString("en-US")} of{" "}
              {writes.total.toLocaleString("en-US")} rows go back to how they
              were: rows it added are deleted, rows it deleted come back, and
              values it changed are put back. Rows changed since the run stay as
              they are.
            </Text>
            <Button loading={card.isUndoing} onClick={card.undoRun}>
              Undo
            </Button>
          </div>
        </Dialog.Content>
      </Dialog>
    </section>
  );
}

function WriteItem({ write }: { write: RunWrite }) {
  return (
    <li className="flex flex-wrap items-baseline gap-x-2">
      {!write.row_gone ? (
        <Link href={rowHref(write.collection_id, write.row_id)}>
          {write.row_title}
        </Link>
      ) : (
        <Text variant="body-sm" weight="medium">
          {write.row_title}
        </Text>
      )}
      <Text variant="small" tone="secondary">
        in {write.collection_name} · {didLine(write)}
        {write.changed_since ? " · changed since" : ""}
      </Text>
    </li>
  );
}
