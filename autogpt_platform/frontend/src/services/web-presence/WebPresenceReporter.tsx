"use client";

import { useMountEffect } from "@/hooks/useMountEffect";
import { useAuthStore } from "@/lib/auth/hooks/useAuthStore";
import { startPresenceReports } from "./helpers";

export function WebPresenceReporter() {
  const userID = useAuthStore((state) => state.user?.id);
  if (!userID) return null;
  return <PresenceReports key={userID} />;
}

function PresenceReports() {
  useMountEffect(startPresenceReports);
  return null;
}
