import { ReadOnlyReasonTooltip } from "@/app/(platform)/library/agents/[id]/components/NewAgentLibraryView/components/ReadOnlyReasonTooltip";
import { Expert } from "@/app/api/__generated__/models/expert";
import {
  Avatar,
  AvatarFallback,
  AvatarImage,
} from "@/components/atoms/Avatar/Avatar";
import { Button } from "@/components/atoms/Button/Button";
import { Icon } from "@/components/atoms/Icon/Icon";
import { Text } from "@/components/atoms/Text/Text";
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuLabel,
  DropdownMenuTrigger,
} from "@/components/molecules/DropdownMenu/DropdownMenu";
import { ArrowDown01Icon } from "@hugeicons/core-free-icons";
import { resolveExpertAvatarUrl } from "@/components/molecules/ExpertAvatar/helpers";

export const MENU_LABEL = "Install for an expert";

interface Props {
  experts: Expert[];
  isAdding: boolean;
  /** Why nothing can be installed, if so. */
  offReason: string | null;
  onAddToLibrary: () => void;
  onAddToExpert: (expert: Expert) => void;
}

/** Installing to your own skills is the main action; the dropdown hands the
 *  skill to one of your experts instead. */
export function InstallSkillButton({
  experts,
  isAdding,
  offReason,
  onAddToLibrary,
  onAddToExpert,
}: Props) {
  if (experts.length === 0) {
    return (
      <ReadOnlyReasonTooltip reason={offReason}>
        <Button
          variant="primary"
          size="small"
          onClick={onAddToLibrary}
          loading={isAdding}
          disabled={offReason !== null}
          className="w-full sm:w-auto"
          data-testid="skill-install-button"
        >
          Install skill
        </Button>
      </ReadOnlyReasonTooltip>
    );
  }

  return (
    <ReadOnlyReasonTooltip reason={offReason}>
      <div className="inline-flex w-full sm:w-auto">
        <Button
          variant="primary"
          size="small"
          onClick={onAddToLibrary}
          loading={isAdding}
          disabled={offReason !== null}
          // oxlint-disable-next-line design-system/no-restyle -- the left half of a split button; Button has no split variant
          className="!rounded-r-none border-r-0 sm:w-auto"
          data-testid="skill-install-button"
        >
          Install skill
        </Button>
        <ExpertInstallMenu
          experts={experts}
          isAdding={isAdding}
          onAddToExpert={onAddToExpert}
        >
          <Button
            variant="primary"
            size="small"
            aria-label={MENU_LABEL}
            disabled={isAdding || offReason !== null}
            // oxlint-disable-next-line design-system/no-restyle -- the right half of a split button; Button has no split variant
            className="!min-w-0 !rounded-l-none border-l border-l-action-foreground/25"
          >
            <Icon icon={ArrowDown01Icon} size={16} aria-hidden />
          </Button>
        </ExpertInstallMenu>
      </div>
    </ReadOnlyReasonTooltip>
  );
}

interface MenuProps {
  experts: Expert[];
  isAdding: boolean;
  onAddToExpert: (expert: Expert) => void;
  children: React.ReactNode;
}

export function ExpertInstallMenu({
  experts,
  isAdding,
  onAddToExpert,
  children,
}: MenuProps) {
  return (
    <DropdownMenu>
      <DropdownMenuTrigger asChild>{children}</DropdownMenuTrigger>
      <DropdownMenuContent align="end" className="min-w-[15rem]">
        <DropdownMenuLabel>
          <Text variant="small" leading="4" as="div" tone="muted">
            {MENU_LABEL}
          </Text>
        </DropdownMenuLabel>
        {experts.map((expert) => (
          <DropdownMenuItem
            key={expert.id}
            disabled={isAdding}
            onSelect={() => onAddToExpert(expert)}
            // oxlint-disable-next-line design-system/no-restyle -- a taller row for the expert's avatar and role
            className="gap-2.5 py-2"
          >
            <Avatar className="h-6 w-6">
              {expert.avatar_url ? (
                <AvatarImage
                  src={resolveExpertAvatarUrl(expert.avatar_url)}
                  alt=""
                />
              ) : null}
              <AvatarFallback>{expert.name}</AvatarFallback>
            </Avatar>
            <span className="min-w-0">
              <span className="block truncate text-foreground-strong">
                {expert.name}
              </span>
              {expert.role ? (
                <span className="block truncate text-caption text-foreground-tertiary">
                  {expert.role}
                </span>
              ) : null}
            </span>
          </DropdownMenuItem>
        ))}
      </DropdownMenuContent>
    </DropdownMenu>
  );
}
