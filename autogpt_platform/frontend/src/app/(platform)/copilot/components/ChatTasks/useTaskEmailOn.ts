import { useGetV1GetNotificationPreferences } from "@/app/api/__generated__/endpoints/auth/auth";
import { okData } from "@/app/api/helpers";
import { useAuthStore } from "@/lib/auth/hooks/useAuthStore";

/** Whether a finished task's email can reach the person: Alerts on and the
 *  address verified. Unknown (still loading) counts as no, so the card never
 *  promises an email that may not come. */
export function useTaskEmailOn() {
  const verified = useAuthStore((state) => state.user?.email_verified);
  const alerts = useGetV1GetNotificationPreferences({
    query: { select: (response) => okData(response)?.alerts_enabled ?? true },
  });
  return alerts.data === true && verified !== false;
}
