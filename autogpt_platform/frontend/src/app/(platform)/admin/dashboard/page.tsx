import { withRoleAccess } from "@/lib/withRoleAccess";
import { redirect } from "next/navigation";
import { ADMIN_HOME_HREF } from "../components/AdminSidebar/helpers";

// This page has no content of its own yet, so send anyone who has it
// bookmarked to the admin home instead of an empty screen.
function RedirectToAdminHome(): never {
  redirect(ADMIN_HOME_HREF);
}

export default async function AdminDashboardPage() {
  "use server";
  const withAdminAccess = await withRoleAccess(["admin"]);
  const Protected = await withAdminAccess(RedirectToAdminHome);
  return <Protected />;
}
