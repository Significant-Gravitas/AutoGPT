import type { CreditTransactionType } from "@/lib/autogpt-server-api";
import { withRoleAccess } from "@/lib/withRoleAccess";
import { Suspense } from "react";
import { AdminUserGrantHistory } from "./components/AdminUserGrantHistory";
import { ExportCopilotUsageButton } from "./components/ExportCopilotUsageButton";
import { ExportCreditTransactionsButton } from "./components/ExportCreditTransactionsButton";

type SpendingDashboardPageSearchParams = {
  page?: string;
  status?: string;
  search?: string;
};

function SpendingDashboard({
  searchParams,
}: {
  searchParams: SpendingDashboardPageSearchParams;
}) {
  const page = searchParams.page ? Number.parseInt(searchParams.page) : 1;
  const search = searchParams.search;
  const status = searchParams.status as CreditTransactionType | undefined;

  return (
    <div className="mx-auto p-0 sm:p-6">
      <div className="flex flex-col gap-4">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <h1 className="text-heading font-bold">User Spending</h1>
            <p className="text-foreground-tertiary">
              Manage user spending balances
            </p>
          </div>
          <div className="flex flex-wrap items-center gap-2">
            <ExportCreditTransactionsButton />
            <ExportCopilotUsageButton />
          </div>
        </div>

        <Suspense
          key={`${page}-${status}-${search}`}
          fallback={
            <div className="py-10 text-center">Loading submissions...</div>
          }
        >
          <AdminUserGrantHistory
            initialPage={page}
            initialStatus={status}
            initialSearch={search}
          />
        </Suspense>
      </div>
    </div>
  );
}

export default async function SpendingDashboardPage({
  searchParams,
}: {
  searchParams: Promise<SpendingDashboardPageSearchParams>;
}) {
  "use server";
  const withAdminAccess = await withRoleAccess(["admin"]);
  const ProtectedSpendingDashboard = await withAdminAccess(SpendingDashboard);
  return <ProtectedSpendingDashboard searchParams={await searchParams} />;
}
