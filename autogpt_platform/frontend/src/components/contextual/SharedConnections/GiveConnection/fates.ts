import {
  ArrowRight02Icon,
  Mail01Icon,
  SquareLock02Icon,
  UserMultiple02Icon,
} from "@hugeicons/core-free-icons";

import type { Fate } from "@/app/(platform)/teams/components/FateList/FateList";
import { joinNames } from "@/app/(platform)/teams/people";
import type { CredentialsMetaResponse } from "@/app/api/__generated__/models/credentialsMetaResponse";
import type { ConnectOwner } from "@/components/contextual/IntegrationsPanel/components/ConnectServiceDialog/owner/ConnectOwner";
import { serviceName } from "@/components/contextual/IntegrationsPanel/helpers";
import { startSentence } from "@/components/molecules/TeamRow/helpers";

import { isSignedOutWhenRemoved, kindOf } from "../connection-kind";
import { actsAs, whatTheyCanDo } from "./helpers";

// More people than these are counted, not named.
const NAMED = 3;
const ONLY_YOU = "You're the only one in it now.";

interface Args {
  connection: CredentialsMetaResponse;
  owner: ConnectOwner;
  // As a sentence says it.
  name: string;
  // By first name, without whoever gives it. Null while they aren't known.
  others: string[] | null;
  // The expert it is given for, which is going to use it.
  expertName: string | undefined;
  email: string | undefined;
}

/** What giving a connection away means, one line each. */
export function fatesOfGiving(args: Args): Fate[] {
  const { connection, name } = args;
  const moves: Fate = {
    icon: ArrowRight02Icon,
    text: `It moves to ${name} and leaves your list`,
    detail: `Workflows that already use it keep working. Yours too, while you're in ${name}.`,
    mark: null,
  };
  const forGood: Fate = {
    icon: SquareLock02Icon,
    text: "You can't take it back",
    detail: `${startSentence(name)} can only remove it${
      isSignedOutWhenRemoved(connection)
        ? `, which signs it out at ${serviceName(connection)} for everyone`
        : ""
    }.`,
    mark: null,
    isWarning: true,
  };
  return [
    ...(kindOf(connection) === "sign-in"
      ? whatTheyGet(args)
      : [whoCanUseIt(args)]),
    moves,
    forGood,
  ];
}

function whoCanUseIt({ connection, owner, name, others }: Args): Fate {
  const unread = `Nobody can read the ${kindOf(connection) === "login" ? "password" : "key"}.`;
  const isOnlyYou = countOthers(owner, others) === 0;
  const all =
    owner.memberCount === null
      ? `Everyone ${owner.kind === "team" ? "in" : "at"} ${name}`
      : `All ${owner.memberCount} members of ${name}`;
  return {
    icon: UserMultiple02Icon,
    text: `${isOnlyYou ? `Anyone who joins ${name}` : all} can use it, and the experts you choose`,
    detail: isOnlyYou ? `${ONLY_YOU} ${unread}` : unread,
    mark: null,
  };
}

function whatTheyGet(args: Args): Fate[] {
  const { connection, email } = args;
  const as = actsAs(connection, email);
  const abilities = whatTheyCanDo(connection, as);
  const { who, detail } = whoActs(args);
  return [
    {
      icon: UserMultiple02Icon,
      text: `${who} will act as ${as} at ${serviceName(connection)}`,
      detail,
      mark: null,
    },
    ...(abilities ? [{ icon: Mail01Icon, mark: null, ...abilities }] : []),
  ];
}

function whoActs({ owner, name, others, expertName }: Args) {
  const count = countOthers(owner, others);
  const isTeam = owner.kind === "team";
  const where = `In ${isTeam ? `${name}'s` : "any team's"} workflows and in their own runs.`;
  if (count === 0 && expertName)
    return {
      who: `${expertName}, ${name}'s expert,`,
      detail: `So will anyone who joins ${name}, in its workflows and in their own runs, and the other experts you choose. ${ONLY_YOU}`,
    };
  if (count === 0)
    return {
      who: `Anyone who joins ${name}`,
      detail: `${where} So will the experts you choose. ${ONLY_YOU}`,
    };
  const first = expertName ? `, starting with ${expertName}` : "";
  return {
    who:
      others && others.length > 0 && others.length <= NAMED
        ? joinNames(others)
        : count === 1
          ? `The other member of ${name}`
          : `The ${count ?? "other"} ${count === null ? "" : "other "}members of ${name}`,
    detail: `${where} So will anyone who joins ${name}, and the experts you choose${first}.`,
  };
}

// Whoever gives it is in there, and already is who the others will act as.
function countOthers({ memberCount }: ConnectOwner, others: string[] | null) {
  if (others) return others.length;
  return memberCount === null ? null : Math.max(0, memberCount - 1);
}
