"use client";

import type { CredentialsMetaResponse } from "@/app/api/__generated__/models/credentialsMetaResponse";
import type { ProviderMetadata } from "@/app/api/__generated__/models/providerMetadata";
import { Link } from "@/components/atoms/Link/Link";
import { Text } from "@/components/atoms/Text/Text";
import type { ReactNode } from "react";
import {
  TabsLine,
  TabsLineList,
  TabsLineTrigger,
  TabsLineContent,
} from "@/components/molecules/TabsLine/TabsLine";
import { useConnectOwner } from "../../owner/ConnectOwner";
import { McpConnectPanel } from "./McpConnectPanel";
import { PublicMCPPanel } from "./PublicMCPPanel";

type AuthMethod = NonNullable<
  ProviderMetadata["mcp_server"]
>["auth_methods"][number];

const METHOD_LABELS: Record<AuthMethod, string> = {
  none: "No sign-in",
  oauth: "Sign in",
  bearer: "API token",
  basic: "Basic authentication",
};

interface Props {
  serviceName: string;
  server: NonNullable<ProviderMetadata["mcp_server"]>;
  onSuccess: (credential?: CredentialsMetaResponse) => void;
  /** Extra buttons for the row that holds Connect. */
  actions?: ReactNode;
}

export function MCPPresetPanel({
  serviceName,
  server,
  onSuccess,
  actions,
}: Props) {
  const methods = server.auth_methods;
  const isSettled = useConnectOwner()?.isSettled ?? false;
  return (
    <div className="flex flex-col gap-4">
      <Text variant="body" tone="secondary">
        {server.setup_instructions}
      </Text>
      <Link href={server.documentation_url} isExternal variant="secondary">
        Official documentation
      </Link>
      {methods.length === 1 ? (
        <PresetMethod
          serviceName={serviceName}
          server={server}
          onSuccess={onSuccess}
          method={methods[0]}
          actions={actions}
        />
      ) : (
        <TabsLine defaultValue={methods[0]}>
          <TabsLineList aria-label="Connection method">
            {methods.map((method) => (
              <TabsLineTrigger key={method} value={method} disabled={isSettled}>
                {METHOD_LABELS[method]}
              </TabsLineTrigger>
            ))}
          </TabsLineList>
          {methods.map((method) => (
            <TabsLineContent key={method} value={method}>
              <PresetMethod
                serviceName={serviceName}
                server={server}
                onSuccess={onSuccess}
                method={method}
                actions={actions}
              />
            </TabsLineContent>
          ))}
        </TabsLine>
      )}
    </div>
  );
}

function PresetMethod({
  serviceName,
  server,
  onSuccess,
  method,
  actions,
}: Props & { method: AuthMethod }) {
  if (method === "none") {
    return server.server_url ? (
      <PublicMCPPanel serverURL={server.server_url} actions={actions} />
    ) : null;
  }
  return (
    <McpConnectPanel
      serviceName={serviceName}
      onSuccess={onSuccess}
      initialServerURL={
        (method === "oauth" ? server.oauth_server_url : null) ??
        server.server_url ??
        ""
      }
      lockServerURL={
        server.connection_mode === "hosted" && !server.allow_custom_url
      }
      allowedAuthMethods={[method]}
      oauthScopes={server.oauth_scopes}
      oauthWriteScopes={server.oauth_write_scopes}
      serverURLOptions={server.server_url_options}
      actions={actions}
    />
  );
}
