import { useState } from "react";
import type { HomeAttentionItem } from "@/app/api/__generated__/models/homeAttentionItem";
import type { HomeTeamExpertAction } from "@/app/api/__generated__/models/homeTeamExpertAction";
import { Button } from "@/components/atoms/Button/Button";
import {
  TEAM_EXPERT_LABELS,
  useTeamExpertAction,
} from "../useTeamExpertAction";
import { TakeOverDialog } from "./TakeOverDialog";

interface Props {
  item: HomeAttentionItem;
  action: HomeTeamExpertAction;
}

export function TeamExpertActions({ item, action }: Props) {
  const { act, isPending } = useTeamExpertAction(item);
  const [isAsking, setIsAsking] = useState(false);
  const label = TEAM_EXPERT_LABELS[action.action].ask;

  async function handleTakeOver() {
    if (await act(action)) setIsAsking(false);
  }

  return (
    <>
      <Button
        variant="secondary"
        size="row"
        loading={isPending}
        aria-label={`${label}: ${item.title}`}
        onClick={() =>
          action.action === "take_over" ? setIsAsking(true) : void act(action)
        }
      >
        {label}
      </Button>
      {action.action === "take_over" ? (
        <TakeOverDialog
          action={action}
          expertName={item.expert?.name ?? "The expert"}
          isOpen={isAsking}
          isPending={isPending}
          onOpenChange={setIsAsking}
          onTakeOver={() => void handleTakeOver()}
        />
      ) : null}
    </>
  );
}
