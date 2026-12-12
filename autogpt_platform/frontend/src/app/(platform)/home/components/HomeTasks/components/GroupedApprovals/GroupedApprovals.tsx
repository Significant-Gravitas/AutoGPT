import { Button } from "@/components/atoms/Button/Button";
import type { HomeTaskApprovalGroup } from "../../types";
import { PaneTitle } from "../PreviewPane/PreviewPaper";
import { PartRow } from "./components/PartRow";
import { partsPaneTitle } from "./helpers";
import type { ApprovalTicks } from "./useApprovalTicks";
import { usePartsShown } from "./usePartsShown";

interface Props {
  cardId: string;
  group: HomeTaskApprovalGroup;
  ticks: ApprovalTicks;
}

/** Every part of a grouped approval as a row with its tick, one column, the
 *  first three then "Show N more". A row opens in place to show its part.
 *  Unticked parts are declined when the card is answered, shown or not. */
export function GroupedApprovals({ cardId, group, ticks }: Props) {
  const shown = usePartsShown(cardId, group.parts);
  return (
    <div className="flex flex-col">
      <PaneTitle>{partsPaneTitle(group)}</PaneTitle>
      <ul aria-label={group.listTitle} className="mt-2 flex flex-col gap-1.5">
        {shown.parts.map((part) => (
          <PartRow
            key={part.id}
            cardId={cardId}
            part={part}
            isOpen={ticks.openId === part.id}
            isTicked={ticks.isTicked(part.id)}
            disabled={ticks.disabled}
            onTick={(ticked) => ticks.setTicked(part.id, ticked)}
            onToggle={() => ticks.toggleOpen(part.id)}
          />
        ))}
      </ul>
      {shown.hidden > 0 ? (
        <Button
          variant="ghost"
          size="small"
          tone="quiet"
          className="mt-1 -ml-3 min-w-0 self-start"
          onClick={shown.showAll}
        >
          {`Show ${shown.hidden} more`}
        </Button>
      ) : null}
    </div>
  );
}
