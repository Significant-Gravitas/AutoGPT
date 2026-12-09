import { Checkbox } from "@/components/atoms/Checkbox/Checkbox";
import { Text } from "@/components/atoms/Text/Text";
import { cn } from "@/lib/utils";
import type { HomeTaskApprovalGroup, HomeTaskApprovalPart } from "../../types";
import { PaneNote, PaneTitle, PreviewPaper } from "../PreviewPane/PreviewPaper";
import type { ApprovalTicks } from "./useApprovalTicks";

interface Props {
  cardId: string;
  group: HomeTaskApprovalGroup;
  ticks: ApprovalTicks;
}

/** Every part of a grouped approval with its tick, and the picked one's
 *  preview. Unticked parts are declined when the card is answered. */
export function GroupedApprovals({ cardId, group, ticks }: Props) {
  const selected = ticks.selected;
  return (
    <div className="flex flex-col">
      <PaneTitle>{group.listTitle}</PaneTitle>
      <ul
        aria-label={group.listTitle}
        className="mt-2 mb-3 grid max-h-[32rem] grid-cols-1 gap-x-2.5 gap-y-1 overflow-y-auto p-0.5 @min-[780px]:grid-cols-2"
      >
        {group.parts.map((part) => (
          <PartRow
            key={part.id}
            cardId={cardId}
            part={part}
            isSelected={selected?.id === part.id}
            isTicked={ticks.isTicked(part.id)}
            disabled={ticks.disabled}
            onTick={(ticked) => ticks.setTicked(part.id, ticked)}
            onPick={() => ticks.select(part.id)}
          />
        ))}
      </ul>
      {selected?.preview ? (
        <div aria-live="polite">
          <PreviewPaper section={selected.preview} />
        </div>
      ) : null}
      <PaneNote>{group.note}</PaneNote>
    </div>
  );
}

interface RowProps {
  cardId: string;
  part: HomeTaskApprovalPart;
  isSelected: boolean;
  isTicked: boolean;
  disabled: boolean;
  onTick: (ticked: boolean) => void;
  onPick: () => void;
}

function PartRow({
  cardId,
  part,
  isSelected,
  isTicked,
  disabled,
  onTick,
  onPick,
}: RowProps) {
  const tickId = `tick-${cardId}-${part.id}`;
  return (
    <li
      className={cn(
        "flex min-w-0 items-center gap-2 rounded-lg px-1.5 py-0.5",
        isSelected && "bg-surface ring-1 ring-border-base",
      )}
    >
      <Checkbox
        id={tickId}
        size="large"
        checked={isTicked}
        disabled={disabled}
        onCheckedChange={(value) => onTick(value === true)}
        aria-label={`Include ${part.title}`}
      />
      {part.preview ? (
        <button
          type="button"
          onClick={onPick}
          aria-pressed={isSelected}
          aria-label={`Read the one for ${part.title}`}
          className={cn(
            ROW_TEXT,
            "rounded-md text-left focus-visible:ring-2 focus-visible:ring-focus focus-visible:outline-none",
          )}
        >
          <PartText part={part} />
        </button>
      ) : (
        <div className={ROW_TEXT}>
          <PartText part={part} />
        </div>
      )}
    </li>
  );
}

// A row with nothing more to show is its text alone; it does not open.
const ROW_TEXT = "flex min-h-10 min-w-0 flex-1 flex-col justify-center py-1";

interface PartTextProps {
  part: HomeTaskApprovalPart;
}

function PartText({ part }: PartTextProps) {
  return (
    <>
      <Text
        as="span"
        variant="body-sm"
        weight="medium"
        tone="primary"
        className="truncate"
      >
        {part.title}
      </Text>
      {part.subtitle ? (
        <Text as="span" variant="small" tone="secondary" className="truncate">
          {part.subtitle}
        </Text>
      ) : null}
    </>
  );
}
