import { ReadOnlyReasonTooltip } from "@/app/(platform)/library/agents/[id]/components/NewAgentLibraryView/components/ReadOnlyReasonTooltip";
import { Expert } from "@/app/api/__generated__/models/expert";
import { Badge } from "@/components/atoms/Badge/Badge";
import { Button } from "@/components/atoms/Button/Button";
import { Icon } from "@/components/atoms/Icon/Icon";
import { Skeleton } from "@/components/atoms/Skeleton/Skeleton";
import {
  ArrowDown01Icon,
  CheckmarkCircle02Icon,
} from "@hugeicons/core-free-icons";
import {
  ExpertInstallMenu,
  InstallSkillButton,
  MENU_LABEL,
} from "./InstallSkillButton";

// Sized and shaped like the small button beside it so the pair reads as one row.
// oxlint-disable-next-line design-system/no-restyle -- the status badge is sized like the button beside it; Badge has no button-sized variant
const STATUS_CLASS = "h-9 rounded-pill px-3.5 text-body";

interface Props {
  slug: string;
  isLoggedIn: boolean;
  isReady: boolean;
  isAdded: boolean;
  isAdding: boolean;
  /** Why nothing can be installed, if so. */
  offReason: string | null;
  experts: Expert[];
  onAdd: () => void;
  onAddToExpert: (expert: Expert) => void;
}

/** The page's one call to action, in the header beside the title. A visitor
 *  gets the same promise, with a return path that makes it true. */
export function SkillActions({
  slug,
  isLoggedIn,
  isReady,
  isAdded,
  isAdding,
  offReason,
  experts,
  onAdd,
  onAddToExpert,
}: Props) {
  return (
    <div aria-live="polite" className="w-full sm:w-auto">
      {!isReady ? (
        <Skeleton className="h-9 w-28 rounded-pill" />
      ) : !isLoggedIn ? (
        <Button
          as="NextLink"
          href={`/signup?next=${encodeURIComponent(`/marketplace/skills/${slug}`)}`}
          variant="primary"
          size="small"
          className="w-full sm:w-auto"
        >
          Install skill
        </Button>
      ) : isAdded ? (
        <div className="flex flex-wrap items-center gap-3">
          <Badge variant="success" className={STATUS_CLASS}>
            <Icon icon={CheckmarkCircle02Icon} size={16} aria-hidden />
            Installed
          </Badge>
          <Button
            as="NextLink"
            href="/library/skills"
            variant="secondary"
            size="small"
          >
            Your skills
          </Button>
          {/* Already in your own skills is no reason not to hand it to an
              expert too, so the dropdown outlives the main action. */}
          {experts.length > 0 ? (
            <ReadOnlyReasonTooltip reason={offReason}>
              <ExpertInstallMenu
                experts={experts}
                isAdding={isAdding}
                onAddToExpert={onAddToExpert}
              >
                <Button
                  variant="secondary"
                  size="small"
                  aria-label={MENU_LABEL}
                  disabled={isAdding || offReason !== null}
                  className="!min-w-0"
                >
                  <Icon icon={ArrowDown01Icon} size={16} aria-hidden />
                </Button>
              </ExpertInstallMenu>
            </ReadOnlyReasonTooltip>
          ) : null}
        </div>
      ) : (
        <InstallSkillButton
          experts={experts}
          isAdding={isAdding}
          offReason={offReason}
          onAddToLibrary={onAdd}
          onAddToExpert={onAddToExpert}
        />
      )}
    </div>
  );
}
