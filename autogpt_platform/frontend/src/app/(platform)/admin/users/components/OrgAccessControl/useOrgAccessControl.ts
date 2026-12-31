"use client";

import { useGetAdminGetOrganizationAccess } from "@/app/api/__generated__/endpoints/admin/admin";
import { okData } from "@/app/api/helpers";
import { useRouter } from "next/navigation";
import { useState } from "react";
import { getSetUpHref, SOMEBODY_NEW } from "../../../organizations/helpers";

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
    // The address in the question may be another one by now.
    setUp: (email: string | undefined, checkedID: string | undefined) => {
      const isSame = email === statusQuery.data?.email;
      router.push(getSetUpHref(checkedID ?? (isSame ? userId : SOMEBODY_NEW)));
    },
  };
}
