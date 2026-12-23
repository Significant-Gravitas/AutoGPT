"use client";

import { LoadingSpinner } from "@/components/atoms/LoadingSpinner/LoadingSpinner";
import { CookieSettingsLink } from "@/components/molecules/CookieSettingsLink/CookieSettingsLink";

import { OtherAccountView } from "./components/OtherAccountView";
import { SessionUnknownView } from "./components/SessionUnknownView";
import { SignedOutView } from "./components/SignedOutView";
import { useOtherAccountPage } from "./useOtherAccountPage";

export default function OtherAccountPage() {
  const {
    user,
    isUserLoading,
    isSessionUnknown,
    isSigningOut,
    handleSignOut,
  } = useOtherAccountPage();

  if (isUserLoading) {
    return (
      <main className="flex min-h-screen items-center justify-center px-4">
        <LoadingSpinner size="large" />
      </main>
    );
  }

  return (
    <main className="flex h-full min-h-[85vh] flex-col items-center justify-center px-4 py-10">
      {user ? (
        <OtherAccountView
          userEmail={user.email ?? null}
          isSigningOut={isSigningOut}
          onSignOut={handleSignOut}
        />
      ) : isSessionUnknown ? (
        <SessionUnknownView />
      ) : (
        <SignedOutView />
      )}
      <CookieSettingsLink className="mt-8" />
    </main>
  );
}
