"use client";

import { getAdminListAnAccountSTeamOrganizations } from "@/app/api/__generated__/endpoints/admin/admin";
import type { OrgPlanSummary } from "@/app/api/__generated__/models/orgPlanSummary";
import { okData } from "@/app/api/helpers";
import { ApiError } from "@/lib/api-error";
import { useState } from "react";
import { ACCOUNT_QUERY_PARAM } from "../../helpers";
import { useSending } from "../../useSending";
import { useTakeParam } from "../../useTakeParam";

type Found =
  | { kind: "nobody"; email: string }
  | { kind: "failed"; email: string }
  | { kind: "organizations"; email: string; organizations: OrgPlanSummary[] };

export function useFindCustomer(onFound: (org: OrgPlanSummary) => void) {
  const [email, setEmail] = useState("");
  const [found, setFound] = useState<Found | null>(null);
  const { isSending, send } = useSending();

  function lookUp(typed: string) {
    const address = typed.trim();
    if (!address) return;
    void send(async () => {
      setFound(null);
      try {
        const organizations = okData(
          await getAdminListAnAccountSTeamOrganizations({ email: address }),
        );
        if (!organizations) throw new Error("The organizations didn't load");
        setFound({ kind: "organizations", email: address, organizations });
        if (organizations.length === 1) onFound(organizations[0]);
      } catch (error) {
        const isNobody = error instanceof ApiError && error.status === 404;
        setFound(
          isNobody
            ? { kind: "nobody", email: address }
            : { kind: "failed", email: address },
        );
      }
    });
  }

  // Admin > Users links here with an account's address.
  useTakeParam(ACCOUNT_QUERY_PARAM, (account) => {
    setEmail(account);
    lookUp(account);
  });

  return {
    email,
    setEmail,
    found,
    isLookingUp: isSending,
    lookUp: () => lookUp(email),
    retry: () => {
      if (found) lookUp(found.email);
    },
  };
}
