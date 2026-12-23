import type { User } from "@/lib/auth/types";
import { SEND_AT_RESET_PLACEHOLDER } from "../SendAtReset/helpers";
import type { ChatPlace } from "./chatPlace";
import { getExpertRoleLabel as getExpertDisplayRoleLabel } from "@/services/experts/expert-role-label";

export const AUTOPILOT_INTRO =
  "Tell me about your work — I'll find what to automate.";

// A role is free text, and the hire flow's own presets come in both shapes:
// some name a person ("Marketer", "Analyst"), others just a domain ("Sales",
// "Support", "Operations"). "I'm Max, your Sales." reads as an unfinished
// sentence, so a domain gets "expert" appended while a role that already
// names a person is used as it was written.
const PERSON_NOUN_SUFFIXES = ["er", "or", "ist", "yst", "ant", "ian"];
// Person-nouns that none of the suffixes catch.
const PERSON_NOUNS = new Set([
  "agent",
  "assistant",
  "chef",
  "chief",
  "expert",
  "head",
  "lead",
  "pro",
  "rep",
  "specialist",
]);

function namesAPerson(role: string) {
  // Only the last word decides: "Customer Success" is a domain even though
  // "Customer" would pass the suffix test on its own.
  const head = role.split(/\s+/).pop()?.toLowerCase() ?? "";
  if (PERSON_NOUNS.has(head)) return true;
  return PERSON_NOUN_SUFFIXES.some((suffix) => head.endsWith(suffix));
}

export function getExpertRoleLabel(role: string) {
  const displayRole = getExpertDisplayRoleLabel(role);
  return namesAPerson(displayRole) ? displayRole : `${displayRole} expert`;
}

export function getIntroLine(
  expert: { name: string; role: string | null } | null,
) {
  if (!expert) return AUTOPILOT_INTRO;
  return `I'm ${expert.name}${getExpertIntroSuffix(expert.role)}`;
}

export function getExpertIntroSuffix(role: string | null) {
  const trimmedRole = role?.trim();
  return trimmedRole
    ? `, your ${getExpertRoleLabel(trimmedRole)}. What should I take on?`
    : ". What should I take on?";
}

export function getExpertInputPlaceholder(expertName: string) {
  return `What should ${expertName} work on?`;
}

// Whole sentences with named slots, filled by `SlottedText`.
export function getGreetingTemplate(hasPlace: boolean) {
  return hasPlace
    ? "Tell {recipient} about your work in {place}{ending}"
    : "Tell {recipient} about your work{ending}";
}

/** Who gets the workflows that Otto or an expert makes in a chat in `place`. */
export function getTeamLineTemplate(place: ChatPlace) {
  switch (place.kind) {
    case "organization":
      return "Workflows {maker} makes belong to all of {organization}: anyone here can run and change them.";
    case "general":
      return "Workflows {maker} makes belong to {place}, the team everyone at {organization} is in.";
    case "private":
      return "Workflows {maker} makes belong to {place}, a private team.";
    case "open":
      return "Workflows {maker} makes belong to {place}.";
  }
}

const LONGEST_NAME_IN_PLACEHOLDER = 20;

function getTeamPlaceholder(placeName: string | null) {
  return placeName && [...placeName].length <= LONGEST_NAME_IN_PLACEHOLDER
    ? `What should ${placeName} work on?`
    : "What should we work on?";
}

interface ComposerPlaceholderArgs {
  readOnlyReason: string | null;
  isAtReset: boolean;
  expertName: string | null;
  isInOrganization: boolean;
  /** The place the greeting names, when it names one. */
  placeName: string | null;
  defaultPlaceholder: string;
}

/** What the message field asks for: why it takes nothing comes first. */
export function getComposerPlaceholder({
  readOnlyReason,
  isAtReset,
  expertName,
  isInOrganization,
  placeName,
  defaultPlaceholder,
}: ComposerPlaceholderArgs) {
  if (readOnlyReason !== null) return readOnlyReason;
  if (isAtReset) return SEND_AT_RESET_PLACEHOLDER;
  if (expertName !== null) return getExpertInputPlaceholder(expertName);
  if (isInOrganization) return getTeamPlaceholder(placeName);
  return defaultPlaceholder;
}

export function getInputPlaceholder(width?: number) {
  if (!width) return "What's your role and what eats up most of your day?";

  if (width < 500) {
    return "I'm a chef and I hate...";
  }
  if (width <= 1080) {
    return "What's your role and what eats up most of your day?";
  }
  return "What's your role and what eats up most of your day? e.g. 'I'm a recruiter and I hate...'";
}

export function getGreetingName(user?: User | null): string | null {
  if (!user) return null;
  const metadata = user.user_metadata as Record<string, unknown> | undefined;
  // preferred_name is the name the user set with the hero's edit-name button —
  // it wins over provider-supplied names, and is used verbatim.
  const preferredName = metadata?.preferred_name;
  if (typeof preferredName === "string" && preferredName.trim()) {
    return preferredName.trim();
  }
  // Email sign-up stores the address's local part as the name; that one was never given.
  const emailName = user.email?.split("@")[0].toLowerCase();
  const givenName = [metadata?.full_name, metadata?.name]
    .map((value) => (typeof value === "string" ? value.trim() : ""))
    .find((value) => value && value.toLowerCase() !== emailName);
  return givenName ? givenName.split(/\s+/)[0] : null;
}
