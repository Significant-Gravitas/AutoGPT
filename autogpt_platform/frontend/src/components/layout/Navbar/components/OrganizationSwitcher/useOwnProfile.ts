import { useGetV2GetUserProfile } from "@/app/api/__generated__/endpoints/store/store";
import { okData } from "@/app/api/helpers";
import { isLogoutInProgress } from "@/lib/autogpt-server-api/helpers";
import { useAuth } from "@/lib/auth/hooks/useAuth";

/** The signed-in person's name and picture, read once for all who show them. */
export function useOwnProfile() {
  const { user, isLoggedIn } = useAuth();
  return useGetV2GetUserProfile({
    query: {
      select: okData,
      enabled: isLoggedIn && !!user && !isLogoutInProgress(),
      queryKey: ["/api/store/profile", user?.id],
    },
  });
}
