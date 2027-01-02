import type { OrgPlanResponse } from "@/app/api/__generated__/models/orgPlanResponse";

import { plural } from "../../../../org-dates";

interface SeatsView {
  label: "Seats" | "People";
  value: string;
  line: string | null;
}

// The server counts seats only while the plan is in effect.
export function describeSeats(
  plan: OrgPlanResponse,
  memberCount: number,
): SeatsView {
  const members = plural(memberCount, "member");
  if (plan.state === "none") {
    const line = "Nobody can be invited until there's a plan.";
    return memberCount <= 1
      ? { label: "Seats", value: "1, yours", line }
      : { label: "People", value: members, line };
  }
  if (plan.state === "ended" || plan.state === "canceled")
    return {
      label: "People",
      value: members,
      line: "Everyone keeps their place",
    };
  if (plan.seats == null)
    return { label: "People", value: members, line: null };

  const used = plan.seats_in_use ?? memberCount;
  const invited = Math.max(0, used - memberCount);
  const who = invited > 0 ? `${members}, ${invited} invited` : members;
  const free = plan.seats - used;
  return {
    label: "Seats",
    value: `${free > 0 ? free : "None"} of ${plan.seats} free`,
    line: free < 0 ? `${used} in use: ${who}` : who,
  };
}
