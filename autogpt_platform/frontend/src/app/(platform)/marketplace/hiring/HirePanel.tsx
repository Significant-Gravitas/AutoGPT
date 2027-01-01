import { ReadOnlyReasonTooltip } from "@/app/(platform)/library/agents/[id]/components/NewAgentLibraryView/components/ReadOnlyReasonTooltip";
import { Button } from "@/components/atoms/Button/Button";
import { Text } from "@/components/atoms/Text/Text";
import type { Org } from "@/services/org-team/store";
import { describeFailed, describeHire, hireLabel } from "./helpers";
import { HireForField } from "./HireForField";
import type { Hiring } from "./useHiring";

interface Props {
  expertName: string;
  company: Org;
  hiring: Hiring;
  isHiring: boolean;
  /** In a panel or a drawer of its own, the list doesn't fold away. */
  alwaysOpen?: boolean;
  onHire: () => void;
}

/** Who the hire is for, what that means, and the button that says it again. */
export function HirePanel({
  expertName,
  company,
  hiring,
  isHiring,
  alwaysOpen,
  onHire,
}: Props) {
  const { hireFor } = hiring;
  return (
    <div className="flex flex-col gap-3">
      <HireForField
        expertName={expertName}
        company={company}
        hireFor={hireFor}
        alwaysOpen={alwaysOpen}
      />
      <HireLine expertName={expertName} hiring={hiring} />
      <HireButton
        expertName={expertName}
        hiring={hiring}
        isHiring={isHiring}
        onHire={onHire}
      />
    </div>
  );
}

interface LineProps {
  expertName: string;
  hiring: Hiring;
}

/** Who will have the expert, and whose connections it uses; or why it can't be
 *  hired for them now. */
export function HireLine({ expertName, hiring }: LineProps) {
  const { failedTeams, askAgain } = hiring.hireFor;
  if (failedTeams.length > 0) {
    return (
      <Text variant="small" tone="secondary" role="status">
        {describeFailed(failedTeams)}{" "}
        <Button variant="link" size="inline-xs" onClick={askAgain}>
          Try again
        </Button>
        {`, or take ${failedTeams.length === 1 ? "it" : "them"} off.`}
      </Text>
    );
  }
  const line = describeHire(expertName, hiring.hireFor.targets);
  return line ? (
    <Text variant="small" tone="secondary">
      {line}
    </Text>
  ) : null;
}

interface ButtonProps {
  expertName: string;
  hiring: Hiring;
  isHiring: boolean;
  onHire: () => void;
}

export function HireButton({
  expertName,
  hiring,
  isHiring,
  onHire,
}: ButtonProps) {
  const {
    canPickTeams,
    targets,
    isNobody,
    offReason,
    isUndecided,
    failedTeams,
  } = hiring.hireFor;
  const isWaiting = isUndecided && failedTeams.length === 0;
  return (
    <ReadOnlyReasonTooltip reason={offReason}>
      <Button
        variant="primary"
        size="small"
        className="w-full"
        loading={isHiring || isWaiting}
        disabled={isNobody || offReason !== null || isUndecided}
        onClick={onHire}
      >
        {canPickTeams ? hireLabel(targets) : `Hire ${expertName}`}
      </Button>
    </ReadOnlyReasonTooltip>
  );
}
