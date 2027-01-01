import {
  ArrowRight02Icon,
  Mail01Icon,
  SquareLock02Icon,
  UserMultiple02Icon,
} from "@hugeicons/core-free-icons";

import type { Fate } from "@/app/(platform)/teams/components/FateList/FateList";
import type { CredentialsMetaResponse } from "@/app/api/__generated__/models/credentialsMetaResponse";
import type { ConnectOwner } from "@/components/contextual/IntegrationsPanel/components/ConnectServiceDialog/owner/ConnectOwner";
import { serviceName } from "@/components/contextual/IntegrationsPanel/helpers";
import { startSentence } from "@/components/molecules/TeamRow/helpers";

import { actsAs, isSignIn, whatTheyCanDo } from "./helpers";

interface Args {
  connection: CredentialsMetaResponse;
  owner: ConnectOwner;
  // As a sentence says it.
  name: string;
  // "Priya and Quinn", or "All 200 members of Finance".
  who: string;
  email: string | undefined;
}

/** What giving a connection away means, one line each. */
export function fatesOfGiving(args: Args): Fate[] {
  const { connection, owner, name } = args;
  const moves: Fate = {
    icon: ArrowRight02Icon,
    text: `It moves to ${name} and leaves your list`,
    detail: `Workflows that already use it keep working. Yours too, while you're in ${name}.`,
    mark: null,
  };
  const forGood = (detail: string): Fate => ({
    icon: SquareLock02Icon,
    text: "You can't take it back",
    detail: `${startSentence(name)} can only remove it${detail}.`,
    mark: null,
    isWarning: true,
  });
  if (isSignIn(connection))
    return [
      ...whoActsAs(args),
      moves,
      forGood(
        `, which signs it out at ${serviceName(connection)} for everyone`,
      ),
    ];
  return [
    {
      icon: UserMultiple02Icon,
      text: `All ${owner.memberCount} members of ${name} can use it, and the experts you choose`,
      detail: `Nobody can read the ${connection.type === "user_password" ? "password" : "key"}.`,
      mark: null,
    },
    moves,
    forGood(""),
  ];
}

function whoActsAs({ connection, owner, name, who, email }: Args): Fate[] {
  const as = actsAs(connection, email);
  const abilities = whatTheyCanDo(connection, as === "you");
  const whose = owner.kind === "team" ? `${name}'s` : "any team's";
  return [
    {
      icon: UserMultiple02Icon,
      text: `${who} will act as ${as} at ${serviceName(connection)}`,
      detail: `In ${whose} workflows and in their own runs. So will anyone who joins ${name}.`,
      mark: null,
    },
    ...(abilities ? [{ icon: Mail01Icon, text: abilities, mark: null }] : []),
  ];
}
