import { withRoleAccess } from "@/lib/withRoleAccess";
import { Suspense } from "react";
import { AdminAgentsDataTable } from "./components/AdminAgentsDataTable";
import { AdminSkillSubmissions } from "./components/AdminSkillSubmissions";
import { parseAdminMarketplaceSearchParams } from "./parseSearchParams";

type MarketplaceAdminPageSearchParams = {
  page?: string;
  // Raw query value; validated against SubmissionStatus before use.
  status?: string;
  search?: string;
};

async function AdminMarketplaceDashboard({
  searchParams,
}: {
  searchParams: MarketplaceAdminPageSearchParams;
}) {
  const { page, status } = parseAdminMarketplaceSearchParams(searchParams);
  const search = searchParams.search;

  return (
    <div className="mx-auto p-6">
      <div className="flex flex-col gap-4">
        <div className="flex items-center justify-between">
          <div>
            <h1 className="text-heading font-bold">Marketplace Management</h1>
            <p className="text-foreground-tertiary">
              Unified view for marketplace management and approval history
            </p>
          </div>
        </div>

        <Suspense
          fallback={
            <div className="py-10 text-center">Loading submissions...</div>
          }
        >
          <AdminAgentsDataTable
            initialPage={page}
            initialStatus={status}
            initialSearch={search}
          />
        </Suspense>

        <div className="mt-6 flex flex-col gap-3">
          <h2 className="text-lead font-semibold">Skill submissions</h2>
          <AdminSkillSubmissions />
        </div>
      </div>
    </div>
  );
}

export default async function AdminMarketplacePage({
  searchParams,
}: {
  searchParams: Promise<MarketplaceAdminPageSearchParams>;
}) {
  "use server";
  const withAdminAccess = await withRoleAccess(["admin"]);
  const ProtectedAdminMarketplace = await withAdminAccess(
    AdminMarketplaceDashboard,
  );
  return <ProtectedAdminMarketplace searchParams={await searchParams} />;
}
