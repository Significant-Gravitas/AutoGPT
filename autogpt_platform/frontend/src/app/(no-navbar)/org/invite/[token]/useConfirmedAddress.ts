import { useQuery } from "@tanstack/react-query";

import { useToast } from "@/components/molecules/Toast/use-toast";
import { authClient } from "@/lib/auth/client";
import type { User } from "@/lib/auth/types";

interface Args {
  user: User | null;
  isNeeded: boolean;
}

/**
 * Whether the signed-in address is confirmed by now. The browser's copy of the
 * session can say no for minutes after the emailed link was opened, so the
 * server is asked: when the page opens, when the person comes back to it, and
 * when they say so.
 */
export function useConfirmedAddress({ user, isNeeded }: Args) {
  const { toast } = useToast();
  const email = user?.email;
  const query = useQuery({
    queryKey: ["invitation-address-confirmed", user?.id, email],
    queryFn: async () => {
      const { data, error } = await authClient.getSession({
        query: { disableCookieCache: true },
      });
      if (error) throw new Error(error.message);
      return data?.user.email === email && data?.user.emailVerified === true;
    },
    enabled: isNeeded,
    staleTime: 0,
    retry: false,
  });

  async function handleCheck() {
    const { data, isError } = await query.refetch();
    if (isError) {
      toast({
        title: "We couldn't check your address",
        description: "Check your connection and try again.",
        variant: "destructive",
      });
    } else if (!data) {
      toast({
        title: "Your address isn't confirmed yet",
        description: `Open the link we sent to ${email} first.`,
      });
    }
  }

  return {
    isConfirmed: query.data === true,
    // The first check alone: after one that failed, every other is loading too.
    isOpening: query.isLoading && !query.isFetched,
    isChecking: query.isFetching,
    handleCheck,
  };
}
