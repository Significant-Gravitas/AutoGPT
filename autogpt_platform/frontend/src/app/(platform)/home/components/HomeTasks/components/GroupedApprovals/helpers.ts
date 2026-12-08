import type { HomeTaskApprovalGroup } from "../../types";

function lower(verb: string) {
  return verb.charAt(0).toLowerCase() + verb.slice(1);
}

/** The main button follows the ticks: "Send all 10", "Send 8 of 10". */
export function approveLabel(group: HomeTaskApprovalGroup, ticked: number) {
  const total = group.parts.length;
  if (ticked === 0) return "None ticked";
  if (total === 1) return `${group.verb} it`;
  if (ticked === total) return `${group.verb} all ${total}`;
  return `${group.verb} ${ticked} of ${total}`;
}

export function declineLabel(group: HomeTaskApprovalGroup) {
  return group.parts.length === 1
    ? `Don't ${lower(group.verb)} it`
    : `Don't ${lower(group.verb)} any`;
}

export function noneTickedReason(group: HomeTaskApprovalGroup) {
  return `Tick at least one ${group.noun.one} to ${lower(group.verb)}, or pick "${declineLabel(group)}".`;
}

/** Said the moment the button is pressed, in the words the server's line
 *  says until the Expert's reply lands ("3 approved. Max is on it."): the
 *  approvals are given, and the Expert's next turn runs them, so the result
 *  card says what came of them. Without a name, the name's sentence is
 *  left out, as the server leaves it out. */
export function approveConfirmation(ticked: number, name: string) {
  return withName(`${ticked} approved.`, name, "is on it.");
}

export function declineConfirmation(
  group: HomeTaskApprovalGroup,
  name: string,
) {
  const them = group.parts.length === 1 ? "it" : "them";
  return withName("None approved.", name, `is carrying on without ${them}.`);
}

function withName(said: string, name: string, then: string) {
  return name ? `${said} ${name} ${then}` : said;
}
