import { withRoleAccess } from "@/lib/withRoleAccess";

import { OAuthAppsView } from "./components/OAuthAppsView/OAuthAppsView";

export default async function OAuthAppsPage() {
  "use server";
  const withAdminAccess = await withRoleAccess(["admin"]);
  const ProtectedOAuthApps = await withAdminAccess(OAuthAppsView);
  return <ProtectedOAuthApps />;
}
