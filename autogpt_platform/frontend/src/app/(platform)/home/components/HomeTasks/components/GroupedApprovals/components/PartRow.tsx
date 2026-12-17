import { ArrowDown01Icon } from "@hugeicons/core-free-icons";
import { Checkbox } from "@/components/atoms/Checkbox/Checkbox";
import { Icon } from "@/components/atoms/Icon/Icon";
import { Text } from "@/components/atoms/Text/Text";
import { cn } from "@/lib/utils";
import type { HomeTaskApprovalPart } from "../../../types";
import { PreviewBody } from "../../PreviewPane/PreviewPaper";
import { tickIdOf } from "../helpers";

interface Props {
  cardId: string;
  part: HomeTaskApprovalPart;
  isOpen: boolean;
  isTicked: boolean;
  disabled: boolean;
  onTick: (ticked: boolean) => void;
  onToggle: () => void;
}

/** One part: its tick, its title and one line, and a chevron that opens it
 *  in place to its meta line and its text. A part with nothing more to
 *  show has no chevron and does not open. */
export function PartRow({
  cardId,
  part,
  isOpen,
  isTicked,
  disabled,
  onTick,
  onToggle,
}: Props) {
  const base = `part-${cardId}-${part.id}`;
  const text = (
    <PartText part={part} titleId={`${base}-title`} lineId={`${base}-line`} />
  );
  return (
    <li className="overflow-hidden rounded-xl border border-separator bg-surface">
      <div className="flex items-center gap-2.5 px-3 py-1.5">
        <Checkbox
          id={tickIdOf(cardId, part.id)}
          size="large"
          checked={isTicked}
          disabled={disabled}
          onCheckedChange={(value) => onTick(value === true)}
          aria-label={`Include ${part.title}`}
        />
        {part.preview ? (
          <button
            type="button"
            aria-expanded={isOpen}
            aria-controls={isOpen ? `${base}-body` : undefined}
            aria-labelledby={`${base}-title`}
            aria-describedby={part.subtitle ? `${base}-line` : undefined}
            onClick={onToggle}
            className="flex min-h-10 min-w-0 flex-1 items-center gap-2 rounded-md py-1 text-left focus-visible:ring-2 focus-visible:ring-focus focus-visible:outline-none"
          >
            {text}
            <Icon
              icon={ArrowDown01Icon}
              size={16}
              tone="subtle"
              motion="transform"
              className={cn("shrink-0", isOpen && "rotate-180")}
              aria-hidden
            />
          </button>
        ) : (
          <div className="flex min-h-10 min-w-0 flex-1 items-center py-1">
            {text}
          </div>
        )}
      </div>
      {isOpen && part.preview ? (
        <div
          id={`${base}-body`}
          className="flex flex-col gap-1.5 border-t border-separator py-2.5 pr-3 pl-10"
        >
          <PreviewBody section={part.preview} size="row" />
        </div>
      ) : null}
    </li>
  );
}

interface TextProps {
  part: HomeTaskApprovalPart;
  titleId: string;
  lineId: string;
}

// The title wraps whole, never cut; its one line keeps to two lines.
function PartText({ part, titleId, lineId }: TextProps) {
  return (
    <span className="flex min-w-0 flex-1 flex-col">
      <Text
        as="span"
        id={titleId}
        variant="body"
        weight="medium"
        tone="primary"
        className="text-pretty break-words"
      >
        {part.title}
      </Text>
      {part.subtitle ? (
        <Text
          as="span"
          id={lineId}
          variant="small"
          tone="secondary"
          className="line-clamp-2 break-words"
        >
          {part.subtitle}
        </Text>
      ) : null}
    </span>
  );
}
