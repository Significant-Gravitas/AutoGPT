"use client";

import { useGetAdminGetOrganizationAccess } from "@/app/api/__generated__/endpoints/admin/admin";
import { okData } from "@/app/api/helpers";
import { useRouter } from "next/navigation";
import { useState } from "react";
import { getSetUpHref } from "../../../organizations/helpers";

export function useOrgAccessControl(userId: string) {
  const router = useRouter();
  const [question, setQuestion] = useState<"turn-on" | "turn-off" | null>(null);
  const statusQuery = useGetAdminGetOrganizationAccess(userId, {
    query: { select: okData },
  });

  return {
    status: statusQuery.data,
    isLoading: statusQuery.isLoading,
    retry: () => void statusQuery.refetch(),
    question,
    ask: setQuestion,
    close: () => setQuestion(null),
    // The address in the question may name another account by now.
    setUp: (_email: string | undefined, checkedID: string | undefined) =>
      router.push(getSetUpHref(checkedID ?? userId)),
  };
}
