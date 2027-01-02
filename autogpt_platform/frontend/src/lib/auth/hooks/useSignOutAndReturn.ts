import { useToast } from "@/components/molecules/Toast/use-toast";
import { useAuth } from "@/lib/auth/hooks/useAuth";
import { useState } from "react";

/**
 * Signs out for somebody who meant another account: signing in with that one
 * brings them back to this same address, unchanged.
 */
export function useSignOutAndReturn() {
  const { logOut } = useAuth();
  const { toast } = useToast();
  const [isSigningOut, setIsSigningOut] = useState(false);

  async function signOutAndReturn() {
    setIsSigningOut(true);
    try {
      await logOut();
    } catch {
      // The sign-out never reached the server, so this account is still
      // signed in: say so, and leave the page open.
      toast({
        title: "Couldn't sign you out",
        description: "Check your connection and try again.",
        variant: "destructive",
      });
      setIsSigningOut(false);
      return;
    }
    // The sign-in page follows it only to a page of this site
    // (sanitizeAuthNext).
    const here = window.location.pathname + window.location.search;
    window.location.href = `/login?next=${encodeURIComponent(here)}`;
  }

  return { isSigningOut, signOutAndReturn };
}
