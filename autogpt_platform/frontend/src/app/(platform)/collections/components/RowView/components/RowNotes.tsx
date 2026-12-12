import type { RowNote } from "@/app/api/__generated__/models/rowNote";
import { Button } from "@/components/atoms/Button/Button";
import { Icon } from "@/components/atoms/Icon/Icon";
import { Input } from "@/components/atoms/Input/Input";
import { RelativeTime } from "@/components/atoms/RelativeTime/RelativeTime";
import { Text } from "@/components/atoms/Text/Text";
import { Delete02Icon } from "@hugeicons/core-free-icons";
import { writerLabel } from "../helpers";
import { useRowNotes } from "./useRowNotes";

interface Props {
  collectionID: string;
  rowID: string;
  notes: RowNote[];
  refresh(): Promise<unknown>;
}

export function RowNotes({ collectionID, rowID, notes, refresh }: Props) {
  const form = useRowNotes({ collectionID, rowID, refresh });
  return (
    <section aria-label="Notes" className="flex flex-col gap-2">
      <Text variant="body" weight="medium">
        Notes
      </Text>
      <Input
        id={`note-${rowID}`}
        label="New note"
        hideLabel
        type="textarea"
        rows={3}
        placeholder="Add a note"
        wrapperClassName="!mb-0"
        value={form.draft}
        onChange={(e) => form.setDraft(e.target.value)}
      />
      <Button
        size="small"
        variant="outline"
        className="self-end"
        loading={form.isAdding}
        disabled={!form.draft.trim()}
        onClick={form.addNote}
      >
        Add note
      </Button>
      {notes.length ? (
        <ul className="flex flex-col gap-2">
          {notes.map((note) => (
            <li
              key={note.id}
              className="flex flex-col gap-1 rounded-lg bg-surface-muted p-2.5"
            >
              <div className="flex items-center justify-between gap-2">
                <Text variant="small" tone="secondary">
                  {writerLabel(note.author)} ·{" "}
                  <RelativeTime date={note.created_at} />
                </Text>
                <Button
                  size="icon-2xs"
                  variant="ghost"
                  tone="quiet-danger"
                  aria-label="Delete note"
                  onClick={() => form.deleteNote(note.id)}
                >
                  <Icon icon={Delete02Icon} size={14} />
                </Button>
              </div>
              <Text variant="body" className="break-words whitespace-pre-wrap">
                {note.body}
              </Text>
            </li>
          ))}
        </ul>
      ) : (
        <Text variant="small" tone="secondary">
          No notes yet.
        </Text>
      )}
    </section>
  );
}
