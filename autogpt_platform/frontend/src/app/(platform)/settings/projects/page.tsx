"use client";

import { ProjectsManager } from "@/app/(platform)/copilot/components/Projects/ProjectsManager";
import { Skeleton } from "@/components/atoms/Skeleton/Skeleton";
import { Flag, useFlagStatus } from "@/services/feature-flags/use-get-flag";
import { notFound } from "next/navigation";

export default function SettingsProjectsPage() {
  const { enabled, ready } = useFlagStatus(Flag.LOCAL_PC_EXECUTOR);
  if (!ready) return <Skeleton className="h-8 w-64" />;
  if (!enabled) notFound();
  return <ProjectsManager />;
}
