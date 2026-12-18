import { Button } from "@/components/atoms/Button/Button";
import { Link } from "@/components/atoms/Link/Link";
import { RelativeTime } from "@/components/atoms/RelativeTime/RelativeTime";
import { Text } from "@/components/atoms/Text/Text";
import {
  Popover,
  PopoverContent,
  PopoverTrigger,
} from "@/components/molecules/Popover/Popover";
import { useState } from "react";
import { acceptLabel, keepLabel, sourceLink, type Held } from "./helpers";

interface Props {
  held: Held;
  field: string;
  /** "amount of INV-2003". */
  label: string;
  readOnly: boolean;
  /** Where a read-only table sends the person to choose. */
  collectionHref?: string;
  align?: "start" | "end";
  /** The row view names the marker; a table cell shows the dot alone. */
  withText?: boolean;
  onUse(): Promise<boolean>;
  onKeep(): Promise<boolean>;
  /** After a choice the marker is gone, so focus goes back to the cell. */
  onChosen(): void;
}

export function HeldValue({
  held,
  field,
  label,
  readOnly,
  collectionHref,
  align = "start",
  withText = false,
  onUse,
  onKeep,
  onChosen,
}: Props) {
  const [open, setOpen] = useState(false);
  const [chosen, setChosen] = useState(false);

  async function choose(write: () => Promise<boolean>) {
    if (!(await write())) return;
    setChosen(true);
    setOpen(false);
    // The write's refetch can remove this dot first, and the close hook with it.
    onChosen();
  }

  return (
    <Popover open={open} onOpenChange={setOpen}>
      <PopoverTrigger asChild>
        {withText ? (
          <Button
            size="inline-xs"
            variant="ghost"
            aria-label={`Newer value for ${label}, from ${held.who}`}
          >
            <HeldDot />
            Newer value
          </Button>
        ) : (
          <Button
            size="icon-2xs"
            shape="sharp"
            variant="ghost"
            aria-label={`${held.who} wrote a newer ${label}`}
          >
            <HeldDot />
          </Button>
        )}
      </PopoverTrigger>
      <PopoverContent
        align={align}
        collisionPadding={12}
        aria-label={`Newer ${label}`}
        className="w-80 max-w-[calc(100vw-1.5rem)]"
        onCloseAutoFocus={(e) => {
          if (chosen) e.preventDefault();
        }}
      >
        <HeldValueBody
          held={held}
          field={field}
          readOnly={readOnly}
          collectionHref={collectionHref}
          onUse={() => choose(onUse)}
          onKeep={() => choose(onKeep)}
        />
      </PopoverContent>
    </Popover>
  );
}

export function HeldDot() {
  return (
    <span
      aria-hidden
      className="size-2 shrink-0 rounded-full bg-brand ring-2 ring-brand/20"
    />
  );
}

function HeldValueBody({
  held,
  field,
  readOnly,
  collectionHref,
  onUse,
  onKeep,
}: {
  held: Held;
  field: string;
  readOnly: boolean;
  collectionHref?: string;
  onUse(): void;
  onKeep(): void;
}) {
  const verbs = held.verbs;
  const source = held.from ? sourceLink(held.from) : null;
  return (
    <div className="flex flex-col gap-3">
      {held.isShort ? (
        <Text variant="body">
          {held.who} {verbs.wrote}
          {held.theirs ? <Value text={held.theirs} /> : null} {verbs.set}
          {held.mine ? <Value text={held.mine} /> : null}.
        </Text>
      ) : (
        <div className="flex flex-col gap-2">
          <Quoted label={`${held.who} ${verbs.wrote}`} text={held.theirs} />
          <Quoted
            label={`You ${verbs.set.replace("after you ", "")}`}
            text={held.mine}
          />
        </div>
      )}
      {readOnly ? null : (
        <div className="flex flex-wrap gap-2">
          <Button
            size="small"
            variant="primary"
            aria-label={held.isShort ? undefined : `Use the newer ${field}`}
            onClick={onUse}
          >
            {acceptLabel(held)}
          </Button>
          <Button
            size="small"
            variant="outline"
            aria-label={held.isShort ? undefined : `Keep my ${field}`}
            onClick={onKeep}
          >
            {keepLabel(held)}
          </Button>
        </div>
      )}
      {held.from || (readOnly && collectionHref) ? (
        <div className="flex flex-wrap items-center gap-x-2 gap-y-1">
          {held.from ? (
            <Text as="span" variant="small" tone="secondary">
              <RelativeTime date={held.from.at} />
            </Text>
          ) : null}
          {source ? <Link href={source.href}>{source.label}</Link> : null}
          {readOnly && collectionHref ? (
            <Link href={collectionHref}>Open the collection to choose</Link>
          ) : null}
        </div>
      ) : null}
    </div>
  );
}

function Value({ text }: { text: string }) {
  return (
    <>
      {" "}
      <Text as="span" variant="body" weight="semibold" className="break-words">
        {text}
      </Text>
    </>
  );
}

function Quoted({ label, text }: { label: string; text: string }) {
  return (
    <div className="flex flex-col gap-1">
      <Text variant="small" tone="secondary">
        {label}
      </Text>
      {/* Scrolls rather than clamps: two values can differ past the fourth line. */}
      <div
        tabIndex={0}
        className="max-h-32 overflow-y-auto rounded-md bg-surface-muted px-2 py-1.5"
      >
        <Text variant="body" className="break-words whitespace-pre-wrap">
          {text || "Nothing"}
        </Text>
      </div>
    </div>
  );
}
