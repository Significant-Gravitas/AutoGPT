"use client";

import { ExpertTemplate } from "@/app/api/__generated__/models/expertTemplate";
import { ReadOnlyReasonTooltip } from "@/app/(platform)/library/agents/[id]/components/NewAgentLibraryView/components/ReadOnlyReasonTooltip";
import { Badge } from "@/components/atoms/Badge/Badge";
import { Button } from "@/components/atoms/Button/Button";
import { Icon } from "@/components/atoms/Icon/Icon";
import { Dialog } from "@/components/molecules/Dialog/Dialog";
import { VoicePicker } from "@/components/organisms/VoicePicker/VoicePicker";
import { useAuth } from "@/lib/auth/hooks/useAuth";
import { trackFunnel } from "@/services/experts/experts-analytics";
import { useHireFlow } from "@/services/experts/useHireFlow";
import { useExpertsLabels } from "@/services/experts/experts-label";
import {
  AddTeamIcon,
  ArrowDown01Icon,
  CheckmarkCircle02Icon,
} from "@hugeicons/core-free-icons";
import { describeOwners } from "../../../hiring/helpers";
import { HireForMenu } from "../../../hiring/HireForMenu";
import { HireSplitButton } from "../../../hiring/HireSplitButton";
import { useHiring } from "../../../hiring/useHiring";

// A small secondary pill, like the team cards' corner buttons.
const HIRE_ICON = <Icon icon={AddTeamIcon} size={16} aria-hidden />;

interface Props {
  expert: ExpertTemplate;
  isHired: boolean;
}

/** The card's corner: Hire, or the badge once the expert is on the team.
 *
 *  One component for both, deliberately. Hiring refetches the roster, which
 *  flips `isHired` while the flow is still mid-air; if the badge replaced the
 *  button as a separate component, the flow's state — the voice picker, the
 *  hand-off to the expert's first thread — would unmount with it. Here the
 *  flow runs the expert page's own hook and outlives the swap. */
export function ExpertHireControl({ expert, isHired }: Props) {
  const { isLoggedIn } = useAuth();
  const {
    hire,
    isHiring,
    isVoicePickOpen,
    hireResult,
    pickVoice,
    skipVoice,
    dismissVoicePick,
    isSavingVoice,
  } = useHireFlow(expert);
  const labels = useExpertsLabels();
  const hiring = useHiring({
    expert,
    isYours: isHired,
    hireForYou: handleHire,
  });
  const { hireFor } = hiring;
  const { company } = hireFor;
  const isBusy = isHiring || hiring.isHiring;
  const isInFlight = isBusy || isVoicePickOpen || hireResult !== null;
  const isOwned = company
    ? hireFor.isNobody && (isHired || hireFor.ownerTeams.length > 0)
    : isHired;

  // The card runs the expert page's hire flow, which reports the hire as
  // `expert_page`, so its hire_started does too.
  function handleHire() {
    trackFunnel("hire_started", {
      template_id: expert.id,
      surface: "expert_page",
    });
    hire();
  }

  let control;
  if (isOwned && !isInFlight) {
    const badge = (
      <Badge
        variant="success"
        // oxlint-disable-next-line design-system/no-restyle -- the hired pill matches the hire button's shape; Badge has no pill size
        className="rounded-pill px-2.5 py-1 shadow-subtle"
      >
        <Icon icon={CheckmarkCircle02Icon} size={14} aria-hidden />
        {company ? describeOwners(hireFor.ownerTeams, isHired) : labels.ownMark}
      </Badge>
    );
    control =
      company && hireFor.canPickTeams ? (
        <div className="flex items-center gap-1.5">
          {badge}
          <HireForMenu
            expertName={expert.name}
            company={company}
            hiring={hiring}
            isHiring={isBusy}
            trigger={
              <button
                type="button"
                aria-label={`Choose who to hire ${expert.name} for`}
                className="flex size-7 items-center justify-center rounded-pill border border-border-base bg-surface shadow-sm transition-colors outline-none hover:bg-surface-muted focus-visible:ring-1 focus-visible:ring-focus"
              >
                <Icon icon={ArrowDown01Icon} size={14} />
              </button>
            }
          />
        </div>
      ) : (
        badge
      );
  } else if (!isLoggedIn) {
    const next = encodeURIComponent(`/marketplace/experts/${expert.id}`);
    control = (
      <Button
        as="NextLink"
        href={`/signup?next=${next}`}
        variant="secondary"
        size="small"
        leftIcon={HIRE_ICON}
      >
        Hire
      </Button>
    );
  } else if (company && hireFor.canPickTeams) {
    control = (
      <HireSplitButton
        expertName={expert.name}
        company={company}
        hiring={hiring}
        isHiring={isBusy}
      />
    );
  } else {
    control = (
      <ReadOnlyReasonTooltip reason={hireFor.offReason}>
        <Button
          variant="secondary"
          size="small"
          loading={isHiring}
          disabled={hireFor.isPending || hireFor.offReason !== null}
          leftIcon={HIRE_ICON}
          onClick={handleHire}
        >
          Hire
        </Button>
      </ReadOnlyReasonTooltip>
    );
  }

  return (
    <>
      {control}
      <Dialog
        styling={{ width: "640px" }}
        controlled={{
          isOpen: isVoicePickOpen,
          set: (open) => {
            if (!open) dismissVoicePick();
          },
        }}
      >
        <Dialog.Content>
          {isVoicePickOpen && hireResult ? (
            <VoicePicker
              name={hireResult.expert.name}
              samples={expert.voice_samples ?? []}
              onPick={pickVoice}
              onSkip={skipVoice}
              isSubmitting={isSavingVoice}
            />
          ) : null}
        </Dialog.Content>
      </Dialog>
    </>
  );
}
