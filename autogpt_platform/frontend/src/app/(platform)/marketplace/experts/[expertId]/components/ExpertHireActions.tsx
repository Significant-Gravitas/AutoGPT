import { PlanLine } from "@/app/(platform)/components/PlanLine/PlanLine";
import { useChatWork } from "@/app/(platform)/components/PlanLine/useChatWork";
import { PlanLinkButton } from "@/app/(platform)/experts/components/PlanLinkButton";
import { useExpertsLabels } from "@/services/experts/experts-label";
import { Expert } from "@/app/api/__generated__/models/expert";
import { Badge } from "@/components/atoms/Badge/Badge";
import { Button } from "@/components/atoms/Button/Button";
import { Icon } from "@/components/atoms/Icon/Icon";
import { Skeleton } from "@/components/atoms/Skeleton/Skeleton";
import { CheckmarkCircle02Icon } from "@hugeicons/core-free-icons";
import { describeOwners } from "../../../hiring/helpers";
import { HireCardChoice } from "../../../hiring/HireCardChoice";
import { HireButton } from "../../../hiring/HirePanel";
import type { Hiring } from "../../../hiring/useHiring";

// Sized and shaped like the small button beside it so the pair reads as one row.
// oxlint-disable-next-line design-system/no-restyle -- the status badge is sized like the button beside it; Badge has no button-sized variant
const STATUS_CLASS = "h-9 rounded-pill px-3.5 text-body";

interface Props {
  expert: Expert;
  hiredExpert: Expert | null;
  isLoggedIn: boolean;
  hiring: Hiring;
  isHiring: boolean;
  /** Hires for the person alone. */
  onHire: () => void;
}

/** The page's one call to action, sitting in the header beside the name.
 *  Signed-out visitors get a sign-up prompt that brings them back here. */
export function ExpertHireActions({
  expert,
  hiredExpert,
  isLoggedIn,
  hiring,
  isHiring,
  onHire,
}: Props) {
  const labels = useExpertsLabels();
  const { hireFor } = hiring;
  const { company } = hireFor;
  const isBusy = isHiring || hiring.isHiring;
  const chats = useChatWork(undefined, { enabled: hiredExpert !== null });

  if (!isLoggedIn) {
    const next = encodeURIComponent(`/marketplace/experts/${expert.id}`);
    return (
      <Button
        as="NextLink"
        href={`/signup?next=${next}`}
        variant="primary"
        size="small"
        className="w-full"
      >
        Get started
      </Button>
    );
  }

  if (hireFor.isPending) return <Skeleton className="h-9 rounded-pill" />;

  if (company) {
    const isOwned = hiredExpert !== null || hireFor.ownerTeams.length > 0;
    const isDone = isOwned && hireFor.isNobody;
    const isChatOff = hiredExpert !== null && chats.offReason !== null;
    return (
      <div className="flex flex-col gap-3">
        <HireCardChoice
          expertName={expert.name}
          company={company}
          hiring={hiring}
          isHiring={isBusy}
        />
        {isDone ? (
          mark(describeOwners(hireFor.ownerTeams, hiredExpert !== null))
        ) : (
          <HireButton
            expertName={expert.name}
            hiring={hiring}
            isHiring={isBusy}
            onHire={() => void hiring.hire()}
          />
        )}
        {hiredExpert ? chat(hiredExpert) : null}
        {/* Why a button here is off: hiring, or the chat with one's own. */}
        {!isDone || isChatOff ? <PlanLine /> : null}
      </div>
    );
  }

  if (hiredExpert) {
    return (
      <div className="flex flex-col gap-2">
        {mark(labels.ownMark)}
        {chat(hiredExpert)}
      </div>
    );
  }

  return (
    <Button
      variant="primary"
      size="small"
      onClick={onHire}
      loading={isHiring}
      className="w-full"
    >
      {`Hire ${expert.name}`}
    </Button>
  );

  function mark(owners: string) {
    return (
      <Badge
        variant="success"
        className={`${STATUS_CLASS} w-full justify-center`}
      >
        <Icon icon={CheckmarkCircle02Icon} size={16} />
        {owners}
      </Badge>
    );
  }

  function chat(hired: Expert) {
    return (
      <PlanLinkButton
        href={`/copilot?expertId=${hired.id}`}
        variant="secondary"
        offReason={chats.offReason}
        isWide
      >
        {`Chat with ${expert.name}`}
      </PlanLinkButton>
    );
  }
}
