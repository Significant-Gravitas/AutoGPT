import { useQuery } from "@tanstack/react-query";
import { useEffect } from "react";

import { useToast } from "@/components/molecules/Toast/use-toast";
import { authClient } from "@/lib/auth/client";
import type { User } from "@/lib/auth/types";

interface Args {
  user: User | null;
  /** The invitation asks for a confirmed address. */
  isNeeded: boolean;
  /** The server refused them for it, whatever their session says. */
  isRefused: boolean;
  onConfirmed: () => void;
}

/**
 * Whether the signed-in address is confirmed by now. The browser's copy of the
 * session can say no for minutes after the emailed link was opened, so the
 * server is asked: when the page opens, when the person comes back to it, and
 * when they say so. After a refusal only the last two count, as the session
 * may have said yes all along.
 */
export function useConfirmedAddress({
  user,
  isNeeded,
  isRefused,
  onConfirmed,
}: Args) {
  const { toast } = useToast();
  const email = user?.email;
  const isDoubted = isNeeded && user?.email_verified === false;
  const query = useQuery({
    queryKey: ["invitation-address-confirmed", user?.id, email],
    queryFn: async () => {
      const { data, error } = await authClient.getSession({
        query: { disableCookieCache: true },
      });
      if (error) throw new Error(error.message);
      return data?.user.email === email && data?.user.emailVerified === true;
    },
    enabled: isDoubted && !isRefused,
    staleTime: 0,
    retry: false,
  });

  async function check() {
    const { data, isError } = await query.refetch();
    if (data && !isError) onConfirmed();
    return { isConfirmed: data === true, isError };
  }

  useEffect(() => {
    if (!isRefused) return;
    function handleReturn() {
      if (document.visibilityState === "visible") void check();
    }
    document.addEventListener("visibilitychange", handleReturn);
    return () => document.removeEventListener("visibilitychange", handleReturn);
  });

  async function handleCheck() {
    const { isConfirmed, isError } = await check();
    if (isError) {
      toast({
        title: "We couldn't check your address",
        description: "Check your connection and try again.",
        variant: "destructive",
      });
    } else if (!isConfirmed) {
      toast({
        title: "Your address isn't confirmed yet",
        description: `Open the link we sent to ${email} first.`,
      });
    }
  }

  return {
    isUnproven: isRefused || (isDoubted && query.data !== true),
    // The first check alone: after one that failed, every other is loading too.
    isOpening: isDoubted && query.isLoading && !query.isFetched,
    isChecking: query.isFetching,
    handleCheck,
  };
}
