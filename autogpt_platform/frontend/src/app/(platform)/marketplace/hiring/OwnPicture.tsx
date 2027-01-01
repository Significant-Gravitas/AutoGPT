import { useGetV2GetUserProfile } from "@/app/api/__generated__/endpoints/store/store";
import { okData } from "@/app/api/helpers";
import { InitialAvatar } from "@/components/layout/Navbar/components/AccountMenu/components/InitialAvatar";
import { useAuth } from "@/lib/auth/hooks/useAuth";

interface Props {
  /** As large as a team's square in a row, or on a chip. */
  size: "row" | "chip";
}

/** The person's picture, as the sidebar shows it. */
export function OwnPicture({ size }: Props) {
  const { user } = useAuth();
  const { data: profile } = useGetV2GetUserProfile({
    query: {
      select: okData,
      enabled: Boolean(user),
      queryKey: ["/api/store/profile", user?.id],
    },
  });
  return (
    <InitialAvatar
      src={profile?.avatar_url ?? ""}
      name={profile?.name || profile?.username}
      username={profile?.username}
      className={size === "row" ? "size-6" : "size-4.5 max-md:size-5"}
    />
  );
}
