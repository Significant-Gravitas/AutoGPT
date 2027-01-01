import { Button } from "@/components/atoms/Button/Button";
import { OrgTile } from "@/components/atoms/OrgTile/OrgTile";
import { TeamTile } from "@/components/atoms/TeamTile/TeamTile";
import { Text } from "@/components/atoms/Text/Text";

import type { ConnectOwner } from "./ConnectOwner";

interface Props {
  owner: ConnectOwner;
  orgAvatarUrl: string | null | undefined;
  isDisabled: boolean;
  onChange: () => void;
}

/** "Which team?", answered: one row, with a way back to the choices. */
export function ChosenOwner({
  owner,
  orgAvatarUrl,
  isDisabled,
  onChange,
}: Props) {
  return (
    <div className="flex items-center gap-3 rounded-xl border border-border-base px-3 py-2">
      {owner.kind === "organization" ? (
        <OrgTile name={owner.name} avatarUrl={orgAvatarUrl} />
      ) : (
        <TeamTile teamId={owner.id} name={owner.name} isDefault={false} />
      )}
      <Text variant="body" weight="medium" className="min-w-0 flex-1">
        For {owner.name}
      </Text>
      <Button
        type="button"
        variant="link"
        size="inline"
        disabled={isDisabled}
        onClick={onChange}
      >
        Change
      </Button>
    </div>
  );
}
