"use client";

import type { CredentialsMetaResponse } from "@/app/api/__generated__/models/credentialsMetaResponse";
import { useOrgWork } from "@/services/org-team/useOrgWork";
import { useState } from "react";

import { Icon } from "@/components/atoms/Icon/Icon";
import { Text } from "@/components/atoms/Text/Text";
import { useCompany } from "@/services/org-team/useCompany";
import { ViewOffSlashIcon } from "@hugeicons/core-free-icons";

import { AIConnectionsSection } from "./components/AIConnectionsSection/AIConnectionsSection";
import { CompanyConnections } from "./components/CompanyConnections/CompanyConnections";
import { ConnectServiceDialog } from "./components/ConnectServiceDialog/ConnectServiceDialog";
import { IntegrationsHeader } from "./components/IntegrationsHeader/IntegrationsHeader";
import { IntegrationsList } from "./components/IntegrationsList/IntegrationsList";
import { AvailableIntegrations } from "./components/AvailableIntegrations/AvailableIntegrations";

const SURFACE_BACKGROUND = {
  page: "bg-surface-muted",
  dialog: "bg-surface",
} as const;

interface Props {
  withHeading?: boolean;
  /** What the panel sits on, so the sticky search matches it. */
  surface?: keyof typeof SURFACE_BACKGROUND;
  preferMcp?: boolean;
  onConnected?: (credential: CredentialsMetaResponse) => void;
}

export function IntegrationsPanel({
  withHeading = true,
  surface = "page",
  preferMcp,
  onConnected,
}: Props) {
  const [isConnectOpen, setIsConnectOpen] = useState(false);
  const [selectedProviderId, setSelectedProviderId] = useState<string | null>(
    null,
  );
  const [query, setQuery] = useState("");
  const openedCompany = useCompany();
  // Only the page has room for what others connected.
  const company = surface === "page" ? openedCompany : null;
  // For the organization that is open: the server refuses a connection there.
  const { offReason } = useOrgWork();

  function openConnect(providerId: string | null = null) {
    setSelectedProviderId(providerId);
    setIsConnectOpen(true);
  }

  return (
    <>
      <IntegrationsHeader
        onConnect={() => openConnect()}
        withTitle={withHeading}
        offReason={offReason}
      />
      <AIConnectionsSection offReason={offReason} />
      <section aria-labelledby="tool-connections-heading">
        <div className="pb-3 pl-4">
          <Text
            variant="small"
            weight="medium"
            as="h2"
            id="tool-connections-heading"
            tone="body"
            transform="uppercase"
            tracking="eyebrow"
          >
            Tools your experts and workflows use
          </Text>
          {company ? (
            <div className="flex items-start gap-2 pt-1">
              <Icon
                icon={ViewOffSlashIcon}
                size={16}
                tone="secondary"
                className="mt-0.5 shrink-0"
              />
              <Text variant="small" tone="secondary">
                Only you can use these, and your own experts. A team&apos;s
                experts never do.
              </Text>
            </div>
          ) : null}
        </div>
        <IntegrationsList
          query={query}
          onQueryChange={setQuery}
          stickyClassName={SURFACE_BACKGROUND[surface]}
          company={company}
        />
      </section>
      {company ? <CompanyConnections company={company} /> : null}
      <AvailableIntegrations
        query={query}
        offReason={offReason}
        onSelect={openConnect}
      />
      <ConnectServiceDialog
        open={isConnectOpen}
        onOpenChange={setIsConnectOpen}
        initialProviderId={selectedProviderId}
        preferMcp={preferMcp}
        onConnected={onConnected}
        askWhose={company ? { orgID: company.id, preset: null } : undefined}
      />
    </>
  );
}
