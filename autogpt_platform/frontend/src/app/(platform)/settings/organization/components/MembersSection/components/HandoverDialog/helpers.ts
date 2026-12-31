import {
  Coins01Icon,
  Folder01Icon,
  RepeatIcon,
  UserEdit01Icon,
  UserMultiple02Icon,
} from "@hugeicons/core-free-icons";

import type { Outcome } from "../Outcomes";

interface Args {
  // Who takes over.
  name: string;
  orgName: string;
  // Null where payments are off.
  credits: { balance: string | null; isKept: boolean } | null;
}

// What the server changes when an organization gets another owner
// (`transfer_ownership` in the backend's orgs/db.py).
export function handoverOutcomes({ name, orgName, credits }: Args): Outcome[] {
  const moved = { fate: "moved", badge: `Moves to ${name}` } as const;
  const kept = { fate: "kept", badge: "Kept" } as const;
  const balance: Outcome[] = credits
    ? [
        {
          icon: Coins01Icon,
          title: "Seeing the credit balance",
          ...(credits.isKept
            ? { detail: "You stay a billing manager", ...kept }
            : {
                detail: credits.balance
                  ? `${credits.balance} today`
                  : undefined,
                ...moved,
              }),
        },
      ]
    : [];
  return [
    {
      icon: UserEdit01Icon,
      title: "Changing roles",
      detail: "And removing anyone with a role",
      ...moved,
    },
    ...balance,
    {
      icon: RepeatIcon,
      title: `Handing ${orgName} over`,
      detail: `Only ${name} can hand it back`,
      ...moved,
    },
    {
      icon: UserMultiple02Icon,
      title: "Managing people and teams",
      detail: "You stay as an admin",
      ...kept,
    },
    { icon: Folder01Icon, title: "Your workflows, chats and files", ...kept },
  ];
}
