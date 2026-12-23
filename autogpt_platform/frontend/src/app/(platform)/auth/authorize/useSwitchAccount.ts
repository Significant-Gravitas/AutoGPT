import { useToast } from "@/components/molecules/Toast/use-toast";
import { useAuth } from "@/lib/auth/hooks/useAuth";
import { useState } from "react";
import { switchAccountPath } from "./helpers";

export function useSwitchAccount() {
  const { logOut } = useAuth();
  const { toast } = useToast();
  const [isSwitching, setIsSwitching] = useState(false);

  async function switchAccount() {
    setIsSwitching(true);
    try {
      await logOut();
    } catch {
      // The sign-out never reached the server, so this account is still
      // signed in: say so, and leave its approval open.
      toast({
        title: "Couldn't sign you out",
        description: "Check your connection and try again.",
        variant: "destructive",
      });
      setIsSwitching(false);
      return;
    }
    window.location.href = switchAccountPath(
      window.location.pathname + window.location.search,
    );
  }

  return { isSwitching, switchAccount };
}
