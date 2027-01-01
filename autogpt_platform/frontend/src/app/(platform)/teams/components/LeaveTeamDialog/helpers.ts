import type { TeamMemberResponse } from "@/app/api/__generated__/models/teamMemberResponse";

import { joinNames } from "../../people";
import { TEAM_FILE_LIMIT } from "../../useTeamFileCount";
import { type CountedFate, line, withExperts } from "../FateList/fates";

/** "2 chats, with Otto", "5 chats, with Otto and 2 others". `names`: whom each
 *  chat is with, the newest first. */
export function describeChats(total: number, names: string[]) {
  if (!total) return "No chats here";
  const count = `${total} ${total === 1 ? "chat" : "chats"}`;
  const [first, ...others] = [...new Set(names)];
  if (!first) return count;
  if (!others.length) return `${count}, with ${first}`;
  return `${count}, with ${first} and ${others.length} ${others.length === 1 ? "other" : "others"}`;
}

export function describeFiles(count: number, isMore: boolean) {
  if (!count && !isMore) return "No files here";
  if (count === 1 && !isMore) {
    return "1 file you made or added here, and its folder";
  }
  const files = isMore ? `${TEAM_FILE_LIMIT} or more files` : `${count} files`;
  return `${files} you made or added here, and their folders`;
}

/** Two of many, and how many more. */
function nameSome(names: string[]) {
  return names.length > 3
    ? `${names[0]}, ${names[1]} and ${names.length - 2} others`
    : joinNames(names);
}

interface OwnWorkflows {
  // Null when they couldn't be read, and there may be some.
  names: string[] | null;
  teamName: string;
  orgName: string;
  // Who gets those that others still use: the organization's owner, by first
  // name. "you" when it is the owner who leaves: the server then lets none of
  // those go. Null when nobody knows who that is, which may be the reader.
  owner: string | null;
}

/** The workflows that go with the last person in the team, or null. Whether
 *  one is listed on the Marketplace the list of them doesn't say. */
export function describeOwnWorkflows({
  names,
  teamName,
  orgName,
  owner,
}: OwnWorkflows): CountedFate | null {
  if (names && !names.length) return null;
  const isOne = names?.length === 1;
  const sentences = isOne
    ? [
        "Nobody else is in the team to keep it.",
        "It is deleted with its Marketplace listing.",
        owner === null
          ? `If somebody else owns ${orgName}, that person gets it when other people still use it, with its listing.`
          : owner !== "you" &&
            `If other people still use it, it goes to ${owner}, who owns ${orgName}, with its listing.`,
      ]
    : [
        "Nobody else is in the team to keep them.",
        "They are deleted with their Marketplace listings.",
        owner === null
          ? `If somebody else owns ${orgName}, that person gets any that other people still use, with their listings.`
          : owner !== "you" &&
            `Any that other people still use go to ${owner}, who owns ${orgName}, with their listings.`,
      ];
  return {
    text: names
      ? `${nameSome(names)}, which ${isOne ? "is" : "are"} yours, not the team's`
      : `Workflows in ${teamName} that are yours, not the team's`,
    mark: "Deleted",
    detail: sentences.filter(Boolean).join(" "),
  };
}

/** "Alex, Quinn and Casey, your own experts here", or two of them and how many
 *  more. `mayHaveFired`: some they fired may be here too. */
export function describeExperts(
  names: string[],
  mayHaveFired: boolean,
): CountedFate {
  if (!names.length) {
    return mayHaveFired
      ? { ...line("Any experts you fired here", true), detail: withExperts() }
      : line("No experts of your own here", false);
  }
  const goesToo = withExperts(names.length === 1 ? names[0] : undefined);
  return {
    ...line(
      `${nameSome(names)}, your own ${names.length === 1 ? "expert" : "experts"} here`,
      true,
    ),
    detail: mayHaveFired ? `${goesToo} And any you fired here.` : goesToo,
  };
}

/** Who could be the next team admin: whoever has been in the team longest
 *  first, and the organization's owner, who can change it anyway, last. */
export function sortCandidates(
  members: TeamMemberResponse[],
  ownerID: string | null,
) {
  return members
    .filter((member) => !member.is_admin)
    .sort(
      (a, b) =>
        Number(a.user_id === ownerID) - Number(b.user_id === ownerID) ||
        new Date(a.joined_at).getTime() - new Date(b.joined_at).getTime(),
    );
}
