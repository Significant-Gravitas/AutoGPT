import {
  getGetV2CheckLocalPcExecutorOauthAppMockHandler200,
  getGetV2CheckMcpSignInMockHandler200,
  getGetV2ListOauthAppsMockHandler200,
} from "@/app/api/__generated__/endpoints/admin/admin.msw";
import type { AdminOAuthApp } from "@/app/api/__generated__/models/adminOAuthApp";
import type { AdminOAuthAppList } from "@/app/api/__generated__/models/adminOAuthAppList";
import type { MCPSignInCheck } from "@/app/api/__generated__/models/mCPSignInCheck";
import type { RegistrationCheck } from "@/app/api/__generated__/models/registrationCheck";
import { server } from "@/mocks/mock-server";

export const EXECUTOR_CLIENT_ID = "autogpt-local-executor";

export function makeApp(overrides: Partial<AdminOAuthApp> = {}): AdminOAuthApp {
  return {
    id: "app-1",
    name: "Billing portal",
    description: "Reads credits",
    client_id: "billing-portal",
    redirect_uris: ["https://billing.example.com/callback"],
    grant_types: ["authorization_code", "refresh_token"],
    scopes: ["IDENTITY", "READ_CREDITS"],
    is_active: true,
    is_public: false,
    created_at: new Date("2026-03-04T12:00:00Z"),
    updated_at: new Date("2026-03-04T12:00:00Z"),
    owner_id: "admin-1",
    owner_email: "admin@example.com",
    ...overrides,
  };
}

export function listOf(
  apps: AdminOAuthApp[],
  totalPages = 1,
): AdminOAuthAppList {
  return {
    apps,
    pagination: {
      total_items: apps.length,
      total_pages: totalPages,
      current_page: 1,
      page_size: 20,
    },
  };
}

export const READY_CHECK: RegistrationCheck = {
  client_id: EXECUTOR_CLIENT_ID,
  registered: true,
  problems: [],
  notes: [],
};

export const UNREGISTERED_CHECK: RegistrationCheck = {
  client_id: EXECUTOR_CLIENT_ID,
  registered: false,
  problems: ["it is not registered"],
  notes: [],
};

export const MCP_SERVER_URL = "https://backend.example.com/api/v2/mcp/";

export const READY_MCP_CHECK: MCPSignInCheck = {
  server_url: MCP_SERVER_URL,
  scopes: ["READ_LIBRARY", "RUN_AGENT"],
  self_registration: false,
  metadata_documents: false,
  apps: [{ id: "mcp-app", name: "Claude Code", client_id: "claude-code" }],
  problems: [],
  notes: [],
};

export const NO_MCP_APP =
  "no registered app that is turned on may ask for every permission the MCP server's tools need, clients may not register themselves (OAUTH_DYNAMIC_CLIENT_REGISTRATION is off), and they may not sign in with a metadata document (OAUTH_CLIENT_ID_METADATA_DOCUMENTS is off)";

export const NO_MCP_APP_CHECK: MCPSignInCheck = {
  ...READY_MCP_CHECK,
  apps: [],
  problems: [NO_MCP_APP],
};

interface Served {
  apps?: AdminOAuthApp[];
  check?: RegistrationCheck;
  mcp?: MCPSignInCheck;
}

export function serve({
  apps = [],
  check = READY_CHECK,
  mcp = READY_MCP_CHECK,
}: Served = {}) {
  server.use(
    getGetV2ListOauthAppsMockHandler200(listOf(apps)),
    getGetV2CheckLocalPcExecutorOauthAppMockHandler200(check),
    getGetV2CheckMcpSignInMockHandler200(mcp),
  );
}
