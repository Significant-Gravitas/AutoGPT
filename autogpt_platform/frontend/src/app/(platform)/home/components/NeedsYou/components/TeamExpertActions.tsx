import { useState } from "react";
import type { HomeAttentionItem } from "@/app/api/__generated__/models/homeAttentionItem";
import type { HomeTeamExpertAction } from "@/app/api/__generated__/models/homeTeamExpertAction";
import { ApproveMoreDialog } from "@/app/(platform)/experts/components/TeamSection/ApproveMoreDialog";
import { ResumeTeamExpertDialog } from "@/app/(platform)/experts/components/TeamSection/ResumeTeamExpertDialog";
import { ReadOnlyReasonTooltip } from "@/components/atoms/Tooltip/ReadOnlyReasonTooltip";
import { Button } from "@/components/atoms/Button/Button";
import {
  TEAM_EXPERT_LABELS,
  type TakeOver,
  useTeamExpertAction,
} from "../useTeamExpertAction";
import { TakeOverDialog } from "./TakeOverDialog";

interface Props {
  /** One of Home's items, or what the expert's own page says of it. */
  item: Pick<HomeAttentionItem, "kind" | "title">;
  expertName: string;
  /** Null for a pause that nobody wanted, or while that isn't known. */
  whoPausedIt: string | null;
  /** Where the button stands. */
  surface: "home" | "expert_page";
  /** While the expert is being fired. */
  isBlocked?: boolean;
  action: HomeTeamExpertAction;
  // Why it can't be done now; the button is then off.
  offReason: string | null;
}

export function TeamExpertActions({
  item,
  expertName,
  whoPausedIt,
  surface,
  isBlocked = false,
  action,
  offReason,
}: Props) {
  const { act, isPending } = useTeamExpertAction(item.kind, surface);
  const [isAsking, setIsAsking] = useState(false);
  const label = TEAM_EXPERT_LABELS[action.action].ask;
  const isPersonsPause =
    action.action === "resume" && action.paused_by_a_person;
  const asksFirst = action.action !== "resume" || isPersonsPause;

  async function handleAnswer(takeOver?: TakeOver) {
    const isDone = await act(action, takeOver);
    if (isDone) setIsAsking(false);
    return isDone;
  }

  return (
    <>
      <ReadOnlyReasonTooltip reason={offReason}>
        <Button
          variant="secondary"
          size="row"
          loading={isPending}
          disabled={offReason !== null || isBlocked}
          aria-label={`${label}: ${item.title}`}
          onClick={() => (asksFirst ? setIsAsking(true) : void act(action))}
        >
          {label}
        </Button>
      </ReadOnlyReasonTooltip>
      {action.action === "take_over" ? (
        <TakeOverDialog
          action={action}
          offReason={offReason}
          isOpen={isAsking}
          isPending={isPending}
          onOpenChange={setIsAsking}
          onTakeOver={handleAnswer}
        />
      ) : null}
      {action.action === "approve_more" ? (
        <ApproveMoreDialog
          place={action}
          expertName={expertName}
          offReason={offReason}
          isOpen={isAsking}
          isPending={isPending}
          onOpenChange={setIsAsking}
          onApprove={() => void handleAnswer()}
        />
      ) : null}
      {isPersonsPause ? (
        <ResumeTeamExpertDialog
          expertName={expertName}
          whoPausedIt={whoPausedIt}
          isOpen={isAsking}
          isPending={isPending}
          onOpenChange={setIsAsking}
          onResume={() => void handleAnswer()}
        />
      ) : null}
    </>
  );
}
