import type { CredentialsMetaResponse } from "@/app/api/__generated__/models/credentialsMetaResponse";
import {
  AuthType,
  type AuthMethod,
} from "@/components/contextual/IntegrationsPanel/components/ConnectServiceDialog/helpers";
import { capturePostHogEvent } from "@/services/analytics/posthog-capture";
import { ConnectToolsEvent } from "@/services/analytics/posthog-events";

export type ConnectToolsSurface = "onboarding_step" | "tour_dialog";

export type ConnectToolsOrigin =
  | "conversation_pick"
  | "inbox_chip"
  | "popular_fallback"
  | "search";

export type ConnectToolsAuthMethod =
  | "oauth2"
  | "mcp_oauth"
  | "mcp_bearer"
  | "api_key"
  | "device_code"
  | "user_password"
  | "host_scoped"
  | "unknown";

export type ConnectToolsCompletionAction = "continue" | "skip" | "dismiss";

export function resolveConnectAuthMethod({
  isMcpPanel,
  credential,
  selectedMethod,
  mcpAuthMethods,
}: {
  isMcpPanel: boolean;
  credential?: CredentialsMetaResponse;
  selectedMethod: AuthMethod | null;
  mcpAuthMethods?: readonly string[];
}): ConnectToolsAuthMethod {
  if (isMcpPanel) {
    if (credential?.type === "api_key") return "mcp_bearer";
    if (credential?.type === "oauth2") return "mcp_oauth";
    if (mcpAuthMethods?.includes("oauth")) return "mcp_oauth";
    if (mcpAuthMethods?.includes("bearer")) return "mcp_bearer";
    return "mcp_oauth";
  }

  switch (selectedMethod) {
    case AuthType.oauth2:
      return "oauth2";
    case AuthType.api_key:
      return "api_key";
    case AuthType.device_code:
      return "device_code";
    case AuthType.user_password:
      return "user_password";
    case AuthType.host_scoped:
      return "host_scoped";
    default:
      break;
  }

  switch (credential?.type) {
    case "oauth2":
      return "oauth2";
    case "api_key":
      return "api_key";
    case "user_password":
      return "user_password";
    case "host_scoped":
      return "host_scoped";
    default:
      return "unknown";
  }
}

export function trackConnectToolsShown({
  surface,
  conversationPickCount,
  inboxPickCount,
  alreadyConnectedCount,
  mailProvider,
}: {
  surface: ConnectToolsSurface;
  conversationPickCount: number;
  inboxPickCount: number;
  alreadyConnectedCount: number;
  mailProvider: string | null;
}) {
  capturePostHogEvent(ConnectToolsEvent.CONNECT_TOOLS_SHOWN, {
    surface,
    conversation_pick_count: conversationPickCount,
    inbox_pick_count: inboxPickCount,
    already_connected_count: alreadyConnectedCount,
    mail_provider: mailProvider,
  });
}

// A tool an inbox chip offered was read from the person's mailbox, so a pick
// made from one is reported without naming the tool.
function pickedToolFields(
  origin: ConnectToolsOrigin,
  providerId: string,
  serviceId: string,
) {
  if (origin === "inbox_chip") return {};
  return { provider_id: providerId, service_id: serviceId };
}

export function trackConnectToolsProviderSelected({
  surface,
  providerId,
  serviceId,
  origin,
  isMcp,
  alreadyConnected,
}: {
  surface: ConnectToolsSurface;
  providerId: string;
  serviceId: string;
  origin: ConnectToolsOrigin;
  isMcp: boolean;
  alreadyConnected: boolean;
}) {
  capturePostHogEvent(ConnectToolsEvent.CONNECT_TOOLS_PROVIDER_SELECTED, {
    surface,
    ...pickedToolFields(origin, providerId, serviceId),
    origin,
    is_mcp: isMcp,
    already_connected: alreadyConnected,
  });
}

export function trackConnectToolsConnected({
  surface,
  providerId,
  serviceId,
  origin,
  authMethod,
  isMcp,
  connectedCountInSession,
}: {
  surface: ConnectToolsSurface;
  providerId: string;
  serviceId: string;
  origin: ConnectToolsOrigin;
  authMethod: ConnectToolsAuthMethod;
  isMcp: boolean;
  connectedCountInSession: number;
}) {
  capturePostHogEvent(ConnectToolsEvent.CONNECT_TOOLS_CONNECTED, {
    surface,
    ...pickedToolFields(origin, providerId, serviceId),
    origin,
    auth_method: authMethod,
    is_mcp: isMcp,
    connected_count_in_session: connectedCountInSession,
  });
}

export function trackConnectToolsCompleted({
  surface,
  action,
  connectedCountInSession,
  connectedFromInboxCount,
  connectedFromConversationCount,
  connectedFromSearchCount,
  connectedProviders,
  inboxPickCount,
  conversationPickCount,
}: {
  surface: ConnectToolsSurface;
  action: ConnectToolsCompletionAction;
  connectedCountInSession: number;
  connectedFromInboxCount: number;
  connectedFromConversationCount: number;
  connectedFromSearchCount: number;
  connectedProviders: string[];
  inboxPickCount: number;
  conversationPickCount: number;
}) {
  capturePostHogEvent(ConnectToolsEvent.CONNECT_TOOLS_COMPLETED, {
    surface,
    action,
    connected_count_in_session: connectedCountInSession,
    connected_from_inbox_count: connectedFromInboxCount,
    connected_from_conversation_count: connectedFromConversationCount,
    connected_from_search_count: connectedFromSearchCount,
    connected_providers: connectedProviders,
    inbox_pick_count: inboxPickCount,
    conversation_pick_count: conversationPickCount,
  });
}
