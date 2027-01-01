import { useState } from "react";
import type { HomeAttentionItem } from "@/app/api/__generated__/models/homeAttentionItem";
import type { HomeTeamExpertAction } from "@/app/api/__generated__/models/homeTeamExpertAction";
import { Button } from "@/components/atoms/Button/Button";
import {
  TEAM_EXPERT_LABELS,
  type TakeOver,
  useTeamExpertAction,
} from "../useTeamExpertAction";
import { ResumeDialog } from "./ResumeDialog";
import { TakeOverDialog } from "./TakeOverDialog";

interface Props {
  item: HomeAttentionItem;
  action: HomeTeamExpertAction;
}

export function TeamExpertActions({ item, action }: Props) {
  const { act, isPending } = useTeamExpertAction(item);
  const [isAsking, setIsAsking] = useState(false);
  const label = TEAM_EXPERT_LABELS[action.action].ask;
  const expertName = item.expert?.name ?? "The expert";
  const isPersonsPause =
    action.action === "resume" && action.paused_by_a_person;
  const asksFirst = action.action === "take_over" || isPersonsPause;

  async function handleAnswer(takeOver?: TakeOver) {
    const isDone = await act(action, takeOver);
    if (isDone) setIsAsking(false);
    return isDone;
  }

  return (
    <>
      <Button
        variant="secondary"
        size="row"
        loading={isPending}
        aria-label={`${label}: ${item.title}`}
        onClick={() => (asksFirst ? setIsAsking(true) : void act(action))}
      >
        {label}
      </Button>
      {action.action === "take_over" ? (
        <TakeOverDialog
          action={action}
          isOpen={isAsking}
          isPending={isPending}
          onOpenChange={setIsAsking}
          onTakeOver={handleAnswer}
        />
      ) : null}
      {isPersonsPause ? (
        <ResumeDialog
          expertName={expertName}
          whoPausedIt={item.description}
          isOpen={isAsking}
          isPending={isPending}
          onOpenChange={setIsAsking}
          onResume={() => void handleAnswer()}
        />
      ) : null}
    </>
  );
}
