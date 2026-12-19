import { withRoleAccess } from "@/lib/withRoleAccess";
import { redirect } from "next/navigation";
import { ADMIN_HOME_HREF } from "./components/AdminSidebar/helpers";

// /admin has no page of its own: open on Users, the screen every install uses.
function RedirectToAdminHome(): never {
  redirect(ADMIN_HOME_HREF);
}

export default async function AdminIndexPage() {
  "use server";
  const withAdminAccess = await withRoleAccess(["admin"]);
  const Protected = await withAdminAccess(RedirectToAdminHome);
  return <Protected />;
}
