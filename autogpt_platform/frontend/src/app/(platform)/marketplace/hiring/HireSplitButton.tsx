import { ReadOnlyReasonTooltip } from "@/app/(platform)/library/agents/[id]/components/NewAgentLibraryView/components/ReadOnlyReasonTooltip";
import { Icon } from "@/components/atoms/Icon/Icon";
import { SplitButton } from "@/components/atoms/SplitButton/SplitButton";
import type { Org } from "@/services/org-team/store";
import { AddTeamIcon } from "@hugeicons/core-free-icons";
import { hireLabel } from "./helpers";
import { HireForMenu } from "./HireForMenu";
import type { Hiring } from "./useHiring";

interface Props {
  expertName: string;
  company: Org;
  hiring: Hiring;
  isHiring: boolean;
}

/** "Hire for Platform", with an arrow that changes who it is for. */
export function HireSplitButton({
  expertName,
  company,
  hiring,
  isHiring,
}: Props) {
  const { targets, isNobody, offReason, isUndecided } = hiring.hireFor;
  return (
    <ReadOnlyReasonTooltip reason={offReason}>
      <SplitButton
        variant="secondary"
        size="small"
        leftIcon={<Icon icon={AddTeamIcon} size={16} aria-hidden />}
        primaryLabel={
          <span className="block max-w-40 truncate">{hireLabel(targets)}</span>
        }
        loading={isHiring}
        disabled={offReason !== null}
        primaryDisabled={isNobody || isUndecided}
        onPrimaryClick={() => void hiring.hire()}
        menuAriaLabel={`Choose who to hire ${expertName} for`}
        renderMenu={(caret) => (
          <HireForMenu
            expertName={expertName}
            company={company}
            hiring={hiring}
            isHiring={isHiring}
            trigger={caret({})}
          />
        )}
      />
    </ReadOnlyReasonTooltip>
  );
}
