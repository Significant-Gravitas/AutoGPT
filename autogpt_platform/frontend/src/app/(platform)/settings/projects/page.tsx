"use client";

import { ProjectsManager } from "@/app/(platform)/copilot/components/Projects/ProjectsManager";
import { Skeleton } from "@/components/atoms/Skeleton/Skeleton";
import { Flag, useFlagStatus } from "@/services/feature-flags/use-get-flag";
import { notFound } from "next/navigation";

export default function SettingsProjectsPage() {
  const localPc = useFlagStatus(Flag.LOCAL_PC_EXECUTOR);
  const projects = useFlagStatus(Flag.LOCAL_PC_PROJECTS);
  if (!localPc.ready || !projects.ready) {
    return <Skeleton className="h-8 w-64" />;
  }
  if (!localPc.enabled || !projects.enabled) notFound();
  return <ProjectsManager />;
}
