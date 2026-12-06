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

/** Said the moment the button is pressed: the approvals are given, and the
 *  Expert's next turn runs them, so the result card says what came of them. */
export function approveConfirmation(
  group: HomeTaskApprovalGroup,
  ticked: number,
  name: string,
) {
  const onIt = `${name} is on it.`;
  if (group.parts.length === 1) {
    const noun = group.noun.one;
    return `${noun.charAt(0).toUpperCase()}${noun.slice(1)} approved. ${onIt}`;
  }
  const noun = ticked === 1 ? group.noun.one : group.noun.many;
  return `${ticked} ${noun} approved. ${onIt}`;
}

export function declineConfirmation(group: HomeTaskApprovalGroup) {
  const total = group.parts.length;
  if (total === 1) return `Not ${group.pastVerb}.`;
  return `None of the ${total} ${group.noun.many} ${group.pastVerb}.`;
}
