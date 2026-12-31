import { Text } from "@/components/atoms/Text/Text";
import { useCreateTeamSelection } from "@/components/contextual/TeamPicker/useCreateTeamSelection";
import { DropdownMenuItem } from "@/components/molecules/DropdownMenu/DropdownMenu";

interface DuplicateItemProps {
  isDisabled: boolean;
  onDuplicate: () => void;
}

export function DuplicateItem({ isDisabled, onDuplicate }: DuplicateItemProps) {
  return (
    <DropdownMenuItem
      onClick={(e) => {
        e.stopPropagation();
        onDuplicate();
      }}
      disabled={isDisabled}
    >
      Duplicate workflow
    </DropdownMenuItem>
  );
}

interface CompanyWideDuplicateItemProps {
  organizationId: string | null;
  isDisabled: boolean;
  onDuplicate: (request: RequestInit) => void;
}

/** The copy of a company-wide workflow is the person's new work, so it goes to
 *  their team. That is worked out here, in an open menu, not on every card. */
export function CompanyWideDuplicateItem({
  organizationId,
  isDisabled,
  onDuplicate,
}: CompanyWideDuplicateItemProps) {
  const { isReady, teamsFailed, retryTeams, teamRequestInit } =
    useCreateTeamSelection(organizationId);

  return (
    <>
      <DuplicateItem
        isDisabled={isDisabled || !isReady}
        onDuplicate={() => onDuplicate(teamRequestInit)}
      />
      {teamsFailed && (
        <DropdownMenuItem
          onClick={(e) => e.stopPropagation()}
          onSelect={(e) => {
            e.preventDefault();
            retryTeams();
          }}
        >
          <span className="flex flex-col">
            <Text as="span" variant="small" tone="secondary">
              We couldn&apos;t load your teams.
            </Text>
            Try again
          </span>
        </DropdownMenuItem>
      )}
    </>
  );
}
