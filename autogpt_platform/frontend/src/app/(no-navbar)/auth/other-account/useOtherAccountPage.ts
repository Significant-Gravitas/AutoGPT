import { useToast } from "@/components/molecules/Toast/use-toast";
import { useAuth } from "@/lib/auth/hooks/useAuth";
import {
  selectIsSessionUnknown,
  useAuthStore,
} from "@/lib/auth/hooks/useAuthStore";
import { useState } from "react";

export function useOtherAccountPage() {
  const { user, isUserLoading, logOut } = useAuth();
  const isSessionUnknown = useAuthStore(selectIsSessionUnknown);
  const { toast } = useToast();
  const [isSigningOut, setIsSigningOut] = useState(false);

  async function handleSignOut() {
    setIsSigningOut(true);
    try {
      await logOut();
    } catch {
      toast({
        title: "Couldn't sign you out",
        description: "Check your connection and try again.",
        variant: "destructive",
      });
    }
    setIsSigningOut(false);
  }

  return {
    user,
    isUserLoading,
    isSessionUnknown,
    isSigningOut,
    handleSignOut,
  };
}
