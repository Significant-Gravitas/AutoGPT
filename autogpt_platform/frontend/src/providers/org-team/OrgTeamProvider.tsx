"use client";

import { ErrorCard } from "@/components/molecules/ErrorCard/ErrorCard";
import { useOrgTeamProvider } from "./useOrgTeamProvider";

interface Props {
  children: React.ReactNode;
}

/**
 * Loads the signed-in user's organization and team into the store, and clears
 * them on sign-out. The page always renders, on the server and in the browser,
 * whatever the workspace's state: screens that list workspace data wait for it
 * themselves. Only a failed lookup of the personal workspace, with
 * organizations off, replaces the page, with a retry.
 */
export default function OrgTeamProvider({ children }: Props) {
  const { showWorkspaceError, retry } = useOrgTeamProvider();

  if (showWorkspaceError) {
    return (
      <ErrorCard
        responseError={{ message: "We couldn't load your workspace." }}
        context="workspace"
        onRetry={retry}
      />
    );
  }

  return <>{children}</>;
}
