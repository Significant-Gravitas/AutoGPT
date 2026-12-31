"use client";

import { useGetV1ListGithubInstallations } from "@/app/api/__generated__/endpoints/integrations/integrations";
import { Link } from "@/components/atoms/Link/Link";
import { Text } from "@/components/atoms/Text/Text";
import { ErrorCard } from "@/components/molecules/ErrorCard/ErrorCard";
import { okData } from "@/app/api/helpers";
import { ApiError } from "@/lib/autogpt-server-api/helpers";
import { useEffect } from "react";

interface Props {
  credentialId: string;
  className?: string;
}

// Shown under a GitHub sign-in that went through a GitHub App: the app only
// reaches the repos it is installed on, so this is where a user picks them.
// It renders nothing for a personal token or an OAuth App, which have no
// installs, and for servers set up without an app.
export function GithubRepoAccess({ credentialId, className }: Props) {
  const { data, isError, error, refetch } = useGetV1ListGithubInstallations(
    credentialId,
    {
      // The focus listener below covers a tab switch too, so React Query's
      // own refocus refetch is off to avoid two calls to GitHub per switch.
      query: { select: okData, retry: false, refetchOnWindowFocus: false },
    },
  );

  // React Query's focus manager listens for visibilitychange, which does not
  // fire when the user installs the app in another window and clicks back.
  useEffect(() => {
    function refreshOnFocus() {
      void refetch();
    }
    window.addEventListener("focus", refreshOnFocus);
    return () => window.removeEventListener("focus", refreshOnFocus);
  }, [refetch]);

  // A failed refetch keeps the data from the last good one. If that says this
  // is no App connection, there is nothing to show, so the error is moot.
  const isAppConnection = Boolean(data?.is_app_connection && data.install_url);
  // The plan check refuses before the server has looked at the token, so this
  // may be an OAuth App sign-in, which has nothing to show here.
  const isPlanRefusal = error instanceof ApiError && error.status === 402;
  if (isError && !isPlanRefusal && (!data || isAppConnection)) {
    return (
      <div className={className}>
        <ErrorCard
          context="GitHub installations"
          httpError={{
            message:
              error instanceof Error
                ? error.message
                : "Could not load GitHub installations.",
          }}
          hint="Reconnect GitHub if this connection is no longer accepted."
          onRetry={() => {
            void refetch();
          }}
        />
      </div>
    );
  }

  if (!data?.is_app_connection || !data.install_url) return null;

  const accounts = data.installations.map(
    ({ account, repository_selection }) =>
      `${account} (${repository_selection === "all" ? "all repos" : "chosen repos"})`,
  );

  return (
    <div className={className}>
      <Text variant="small" tone="secondary">
        {accounts.length > 0
          ? `GitHub access: ${accounts.join(", ")}.`
          : "The app isn't installed on any repo yet, so this connection can't see your code."}
      </Text>
      <Text variant="small" tone="secondary">
        <Link href={data.install_url} isExternal variant="secondary">
          {accounts.length > 0
            ? "Choose which repos it can reach"
            : "Choose repos to give it"}
        </Link>
      </Text>
    </div>
  );
}
