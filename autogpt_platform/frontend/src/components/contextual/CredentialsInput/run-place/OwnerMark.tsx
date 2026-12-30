import { Avatar, AvatarFallback } from "@/components/atoms/Avatar/Avatar";
import { OrgTile } from "@/components/atoms/OrgTile/OrgTile";
import { TeamTile } from "@/components/atoms/TeamTile/TeamTile";
import { useAuth } from "@/lib/auth/hooks/useAuth";

import type { RunPlace, whoseIs } from "./helpers";

interface Props {
  whose: ReturnType<typeof whoseIs>;
  place: RunPlace;
}

/** The face or tile of whoever a connection belongs to. */
export function OwnerMark({ whose, place }: Props) {
  const { user } = useAuth();
  if (whose === "team" && place.team)
    return (
      <TeamTile
        teamId={place.team.id}
        name={place.team.name}
        isDefault={false}
      />
    );
  if (whose === "organization")
    return <OrgTile name={place.orgName} avatarUrl={place.orgAvatarUrl} />;
  if (whose === "platform") return null;
  return (
    <Avatar className="size-6">
      <AvatarFallback size={24}>{user?.email ?? "You"}</AvatarFallback>
    </Avatar>
  );
}
