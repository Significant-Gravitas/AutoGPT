import { useQueryClient } from "@tanstack/react-query";

import {
  getGetV1ListSharedSignInScopesQueryOptions,
  useGetV1ListSharedSignInScopes,
} from "@/app/api/__generated__/endpoints/integrations/integrations";
import { okData } from "@/app/api/helpers";
import { toastIfConnectPlanRequired } from "@/components/contextual/PaywallToast/helpers";
import { getTenantRequestInit } from "@/components/contextual/TeamPicker/helpers";
import { ApiError } from "@/lib/autogpt-server-api/helpers";

import type { ConnectOwner } from "./ConnectOwner";
import { SignInNotBegun, sayNotBegun } from "./sign-in-not-begun";

/** What a sign-in for a team or the organization asks each service for: all
 *  of it at once, because theirs can't be widened later as a person's own
 *  is. */
export function useSignInAsks(orgID: string, owner: ConnectOwner) {
  const queryClient = useQueryClient();
  const params = owner.kind === "team" ? { team_id: owner.id } : undefined;
  const request = getTenantRequestInit(orgID, null);
  const { data, isLoading, isError, refetch } = useGetV1ListSharedSignInScopes(
    params,
    {
      request,
      query: { enabled: owner.kind !== "you", select: okData },
    },
  );
  const find = (asks: typeof data, service: string) =>
    asks?.find(({ provider }) => provider === service) ?? null;

  async function readAgain(service: string) {
    const { isError: isUnreadable, error } = await refetch();
    if (!isUnreadable) return;
    if (!toastIfConnectPlanRequired(error, service, orgID)) sayNotBegun();
  }

  async function read() {
    try {
      const response = await queryClient.fetchQuery(
        getGetV1ListSharedSignInScopesQueryOptions(params, { request }),
      );
      return okData(response);
    } catch (error) {
      // Without a plan nothing is connected either, and that is said.
      if (error instanceof ApiError && error.status === 402) throw error;
      throw new SignInNotBegun();
    }
  }

  return {
    /** Null where the service's own default is enough, or it isn't known. */
    askOf: (service: string) =>
      owner.kind === "you" ? null : find(data, service),
    areAsksLoading: isLoading,
    /** They are read again first, so that what the service is going to ask for
     *  is said before its window opens. */
    readAsksAgain: isError && !data && owner.kind !== "you" ? readAgain : null,
    /** To ask for, once it is known: without it the sign-in would allow
     *  nothing, so none is begun. */
    scopesToAsk: async (service: string) => {
      const asks = data ?? (await read());
      return find(asks, service)?.scopes;
    },
  };
}
