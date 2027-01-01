import { useToast } from "@/components/molecules/Toast/use-toast";
import { useAuth } from "@/lib/auth/hooks/useAuth";
import { useState } from "react";
import { logInAgainPath } from "./helpers";

export function useLogOutOfApproval() {
  const { logOut } = useAuth();
  const { toast } = useToast();
  const [isLoggingOut, setIsLoggingOut] = useState(false);

  async function handleLogOut() {
    setIsLoggingOut(true);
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
      setIsLoggingOut(false);
      return;
    }
    window.location.href = logInAgainPath(
      window.location.pathname + window.location.search,
    );
  }

  return { isLoggingOut, handleLogOut };
}
