import {
  getGetV2CheckLocalPcExecutorOauthAppMockHandler200,
  getGetV2ListOauthAppsMockHandler200,
} from "@/app/api/__generated__/endpoints/admin/admin.msw";
import type { AdminOAuthApp } from "@/app/api/__generated__/models/adminOAuthApp";
import type { AdminOAuthAppList } from "@/app/api/__generated__/models/adminOAuthAppList";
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

export function serve({
  apps = [],
  check = READY_CHECK,
}: { apps?: AdminOAuthApp[]; check?: RegistrationCheck } = {}) {
  server.use(
    getGetV2ListOauthAppsMockHandler200(listOf(apps)),
    getGetV2CheckLocalPcExecutorOauthAppMockHandler200(check),
  );
}
