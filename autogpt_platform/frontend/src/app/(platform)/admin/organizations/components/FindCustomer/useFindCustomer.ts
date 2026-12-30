"use client";

import { getAdminListAnAccountSTeamOrganizations } from "@/app/api/__generated__/endpoints/admin/admin";
import type { OrgPlanSummary } from "@/app/api/__generated__/models/orgPlanSummary";
import { okData } from "@/app/api/helpers";
import { useMountEffect } from "@/hooks/useMountEffect";
import { ApiError } from "@/lib/api-error";
import { useQueryState } from "nuqs";
import { useState } from "react";
import { ACCOUNT_QUERY_PARAM } from "../../helpers";
import { useSending } from "../../useSending";

type Found =
  | { kind: "nobody"; email: string }
  | { kind: "failed"; email: string }
  | { kind: "organizations"; email: string; organizations: OrgPlanSummary[] };

export function useFindCustomer(onOpen: (org: OrgPlanSummary) => void) {
  const [account, setAccount] = useQueryState(ACCOUNT_QUERY_PARAM);
  const [email, setEmail] = useState(account ?? "");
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
        if (organizations.length === 1) onOpen(organizations[0]);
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

  // Admin > Users links here with an account's address. It is looked up once
  // and leaves the page's own address, where browsers and logs keep it.
  useMountEffect(() => {
    if (!account) return;
    lookUp(account);
    void setAccount(null, { history: "replace" });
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
