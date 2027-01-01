import { withRoleAccess } from "@/lib/withRoleAccess";
import { TeamCustomers } from "./components/TeamCustomers/TeamCustomers";

export default async function AdminOrganizationsPage() {
  "use server";
  const withAdminAccess = await withRoleAccess(["admin"]);
  const ProtectedTeamCustomers = await withAdminAccess(TeamCustomers);
  return <ProtectedTeamCustomers />;
}
