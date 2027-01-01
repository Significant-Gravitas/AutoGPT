import type { Expert } from "@/app/api/__generated__/models/expert";
import { ExpertAvatar } from "@/components/molecules/ExpertAvatar/ExpertAvatar";
import { getExpertTitle } from "@/services/experts/expert-role-label";
import { EditBudgetDialog } from "../[expertId]/components/EditBudgetDialog/EditBudgetDialog";
import {
  getExpertCover,
  getExpertRosterStatus,
  getThisWeekSpendLabel,
  type ExpertRosterStatus,
} from "../helpers";
import { ExpertNotices } from "./ExpertNotices";
import { ChatWithExpertButton } from "./ExpertRow/ChatWithExpertButton";
import { ExpertRow } from "./ExpertRow/ExpertRow";
import { useExpertTeamCard } from "./ExpertTeamCard/useExpertTeamCard";
import { FireExpertDialog } from "./FireExpertDialog/FireExpertDialog";
import { FireExpertMenu } from "./FireExpertMenu/FireExpertMenu";

const MARKS = {
  idle: null,
  working: { label: "Working", tone: "success" },
  "needs-you": { label: "Needs you", tone: "warning" },
} as const satisfies Record<ExpertRosterStatus, unknown>;

interface Props {
  expert: Expert;
  offReason: string | null;
  chatOffReason: string | null;
  onChat: (expertId: string) => void;
}

/** One of the person's own experts on a phone, inside a company. */
export function OwnExpertRow({
  expert,
  offReason,
  chatOffReason,
  onChat,
}: Props) {
  const card = useExpertTeamCard(expert);
  const { color } = getExpertCover(expert);

  return (
    <ExpertRow
      href={`/experts/${expert.id}`}
      name={expert.name}
      detail={getExpertTitle(expert.job_title, expert.role)}
      color={color}
      face={
        <ExpertAvatar
          name={expert.name}
          avatarUrl={expert.avatar_url}
          backgroundColor={color}
          size={40}
          frame="outline"
        />
      }
      mark={MARKS[getExpertRosterStatus(expert)]}
      actions={
        <>
          <ChatWithExpertButton
            name={expert.name}
            offReason={chatOffReason}
            onClick={() => onChat(expert.id)}
          />
          <FireExpertMenu
            expertName={expert.name}
            connectionsHref={`/experts/${expert.id}?tab=integrations`}
            onEditBudget={card.openBudget}
            onFire={card.openFire}
            isQuiet
            testId="expert-row-actions"
          />
        </>
      }
    >
      <ExpertNotices
        expert={expert}
        isRetryingSetup={card.isRetryingSetup}
        onRetrySetup={card.retrySetup}
        isResuming={card.isResuming}
        offReason={offReason}
        onResume={card.handleResume}
      />
      <EditBudgetDialog
        expert={expert}
        note={`This week: ${getThisWeekSpendLabel(expert)}`}
        open={card.isBudgetOpen}
        onClose={card.closeBudget}
      />
      <FireExpertDialog
        expertId={expert.id}
        expertName={expert.name}
        open={card.isFireOpen}
        onClose={card.closeFire}
      />
    </ExpertRow>
  );
}
