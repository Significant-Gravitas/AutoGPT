"use client";

import {
  getAdminListOrganizationAccess,
  getGetAdminListAnAccountSTeamOrganizationsQueryOptions,
  getGetAdminListOrganizationAccessQueryKey,
} from "@/app/api/__generated__/endpoints/admin/admin";
import type { OrgAccessGrantInfo } from "@/app/api/__generated__/models/orgAccessGrantInfo";
import type { PendingCustomerSetup } from "@/app/api/__generated__/models/pendingCustomerSetup";
import { okData } from "@/app/api/helpers";
import { useQueries, useQuery } from "@tanstack/react-query";
import { normalizeAddress } from "../AddressCheck/checkAddress";
import { ACCESS_FROM_SETUP } from "../TakeBackDialog/helpers";

// The most accounts the server gives in one answer.
const PAGE_SIZE = 200;

export interface NoPlanAccount {
  grant: OrgAccessGrantInfo;
  /** The organizations they own, none with a plan. */
  owned: string[];
}

interface Args {
  setups: PendingCustomerSetup[] | undefined;
  /** It takes a request for each account, so not before staff look. */
  isEnabled: boolean;
}

/** The accounts staff turned on by hand that have no plan, and none waiting. */
export function useNoPlanAccounts({ setups, isEnabled }: Args) {
  const grantsQuery = useQuery({
    queryKey: [...getGetAdminListOrganizationAccessQueryKey(), "all"],
    queryFn: loadAll,
    enabled: isEnabled,
    staleTime: 0,
  });
  const waiting = new Set(
    setups?.map((setup) => normalizeAddress(setup.email)),
  );
  const byHand = (grantsQuery.data ?? []).filter(
    (grant) =>
      grant.note !== ACCESS_FROM_SETUP &&
      !waiting.has(normalizeAddress(grant.email)),
  );
  const queries = useQueries({
    queries: byHand.map((grant) =>
      getGetAdminListAnAccountSTeamOrganizationsQueryOptions(
        { user_id: grant.user_id },
        { query: { select: okData, enabled: isEnabled, staleTime: 0 } },
      ),
    ),
  });
  const accounts = byHand.flatMap<NoPlanAccount>((grant, index) => {
    const organizations = queries[index].data;
    if (!organizations) return [];
    const owned = organizations.filter(
      (org) => org.owner_user_id === grant.user_id,
    );
    return owned.some((org) => org.plan !== null)
      ? []
      : [{ grant, owned: owned.map((org) => org.name) }];
  });
  const isLoading =
    grantsQuery.isLoading || queries.some((query) => query.isLoading);
  const isError = grantsQuery.isError || queries.some((query) => query.isError);

  return {
    accounts,
    isLoading,
    isError,
    /** Known once every account was looked at. */
    count:
      grantsQuery.data && !isLoading && !isError ? accounts.length : undefined,
    retry: () => {
      if (grantsQuery.isError) void grantsQuery.refetch();
      queries.forEach((query) => {
        if (query.isError) void query.refetch();
      });
    },
  };
}

async function loadAll({ signal }: { signal: AbortSignal }) {
  const grants = new Map<string, OrgAccessGrantInfo>();
  for (let page = 1; ; page += 1) {
    const answer = okData(
      await getAdminListOrganizationAccess(
        { page, page_size: PAGE_SIZE },
        { signal },
      ),
    );
    if (!answer) throw new Error("The accounts didn't load");
    answer.grants.forEach((grant) => grants.set(grant.user_id, grant));
    if (answer.grants.length === 0 || page * PAGE_SIZE >= answer.total) break;
  }
  return [...grants.values()];
}
