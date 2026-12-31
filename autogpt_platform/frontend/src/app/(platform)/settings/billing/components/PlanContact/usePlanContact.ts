import { useOrgPlan } from "@/services/org-team/useOrgPlan";

import { useEmailAddress } from "./useEmailAddress";
import { usePlanWriter } from "./usePlanWriter";

export function usePlanContact() {
  const { plan, orgName } = useOrgPlan();
  const { need, seatCount, openEmail, closeEmail } = useEmailAddress();
  const { isReady, ...writer } = usePlanWriter({
    plan,
    isWriting: need !== null,
  });

  return {
    plan,
    orgName,
    isEmailReady: isReady,
    writer,
    need: need === "credits" && !writer.canSeeBalance ? null : need,
    seatCount,
    openEmail,
    closeEmail,
  };
}
