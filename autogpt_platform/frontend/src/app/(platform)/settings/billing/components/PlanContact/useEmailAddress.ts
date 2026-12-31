import { parseAsInteger, parseAsStringLiteral, useQueryStates } from "nuqs";

import {
  LINKED_EMAILS,
  type EmailNeed,
} from "@/components/contextual/PlanContact/autogpt-message";

// The address holds which message to AutoGPT is open, so other pages can link
// to one: `/settings/billing?email=seats&count=3`.
export function useEmailAddress() {
  const [{ email, count }, setAddress] = useQueryStates({
    email: parseAsStringLiteral(LINKED_EMAILS),
    count: parseAsInteger,
  });

  function openEmail(need: EmailNeed) {
    void setAddress({ email: need });
  }

  function closeEmail() {
    void setAddress({ email: null, count: null });
  }

  return {
    need: email,
    seatCount: count && count > 0 ? count : null,
    openEmail,
    closeEmail,
  };
}
