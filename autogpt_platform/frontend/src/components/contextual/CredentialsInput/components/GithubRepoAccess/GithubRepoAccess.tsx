"use client";

import { useGetV1ListGithubInstallations } from "@/app/api/__generated__/endpoints/integrations/integrations";
import { Link } from "@/components/atoms/Link/Link";
import { Text } from "@/components/atoms/Text/Text";
import { okData } from "@/app/api/helpers";

interface Props {
  credentialId: string;
  className?: string;
}

// Shown under a GitHub sign-in that went through a GitHub App: the app only
// reaches the repos it is installed on, so this is where a user picks them.
// It renders nothing for a personal token or an OAuth App, which have no
// installs, and for servers set up without an app.
export function GithubRepoAccess({ credentialId, className }: Props) {
  const { data } = useGetV1ListGithubInstallations(credentialId, {
    query: { select: okData, retry: false, refetchOnWindowFocus: "always" },
  });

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
