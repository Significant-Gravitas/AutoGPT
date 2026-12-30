import type { HomeTaskCardView } from "../../../types";
import { GroupedApprovals } from "../../GroupedApprovals/GroupedApprovals";
import type { ApprovalTicks } from "../../GroupedApprovals/useApprovalTicks";
import { PreviewPane } from "../../PreviewPane/PreviewPane";
import { StepsPane } from "../../StepsPane/StepsPane";

interface Props {
  card: HomeTaskCardView;
  ticks: ApprovalTicks;
}

/** The right pane: the parts to tick, the to-do list, or one preview. */
export function AskWork({ card, ticks }: Props) {
  if (card.approvals && card.approvals.parts.length > 1) {
    return (
      <GroupedApprovals cardId={card.id} group={card.approvals} ticks={ticks} />
    );
  }
  if (!card.work) return null;
  if (card.work.kind === "steps") {
    return (
      <StepsPane
        title={card.work.title}
        steps={card.work.steps}
        note={card.work.note}
        // A stuck task shows where it failed; a result's task has finished.
        waiting={card.kind !== "stuck" && card.kind !== "result"}
      />
    );
  }
  return <PreviewPane sections={card.work.sections} note={card.work.note} />;
}
