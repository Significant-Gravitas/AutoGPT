import type { WorkPlace } from "./workPlace";

export type TeamAction =
  | "import"
  | "upload"
  | "save"
  | "duplicate"
  | "schedule"
  | "folder"
  | "add";

interface ActionWords {
  /** The button in a person's own place, where there is no team to name. */
  own: string;
  /** The button in a company, with the place in its slot. */
  inPlace: string;
  /** Over the list of teams. */
  title: string;
  busy: string;
}

export const ACTION_WORDS: Record<TeamAction, ActionWords> = {
  import: {
    own: "Import",
    inPlace: "Import to {place}",
    title: "Import to",
    busy: "Importing...",
  },
  upload: {
    own: "Upload",
    inPlace: "Upload to {place}",
    title: "Upload to",
    busy: "Uploading...",
  },
  save: {
    own: "Save workflow",
    inPlace: "Save to {place}",
    title: "Save this workflow to",
    busy: "Saving...",
  },
  duplicate: {
    own: "Duplicate",
    inPlace: "Duplicate to {place}",
    title: "Duplicate to",
    busy: "Duplicating...",
  },
  schedule: {
    own: "Schedule",
    inPlace: "Schedule in {place}",
    title: "Schedule in",
    busy: "Creating schedule...",
  },
  folder: {
    own: "Create folder",
    inPlace: "Create in {place}",
    title: "Create this folder in",
    busy: "Creating...",
  },
  add: {
    own: "Add",
    inPlace: "Add to {place}",
    title: "Add to",
    busy: "Adding...",
  },
};

export const WORKFLOW_LIST_NOTE =
  "Whoever is in the team can run and change this workflow.";

export function getCompanyWideDetail(organizationName: string) {
  return `Company-wide. For all of ${organizationName}, not one team.`;
}

// A longer name comes first in its sentence, so the rest stays in one piece.
const LONGEST_NAME_IN_SENTENCE = 20;

function countMembers(count: number) {
  return `${count} ${count === 1 ? "member" : "members"}`;
}

/** Under the button: who gets what it makes. */
export function getActionLine(
  action: TeamAction,
  { name, team }: WorkPlace,
  organizationMemberCount: number,
) {
  if (action === "folder") {
    return `Your own folder, kept with the workflows in ${name}.`;
  }
  if (action === "schedule") {
    return `Your own schedule, kept with the workflows in ${name}.`;
  }
  if (!team) {
    return `All ${countMembers(organizationMemberCount)} of ${name} can run and change it.`;
  }
  const count = team.memberCount ?? null;
  if (count === null) return `Everyone in ${name} can run and change it.`;
  return [...name].length > LONGEST_NAME_IN_SENTENCE
    ? `${name}: its ${countMembers(count)} can run and change it.`
    : `The ${countMembers(count)} of ${name} can run and change it.`;
}

/** Under the button of a workflow that has its place already. */
export function getSavedLine({ name, team }: WorkPlace) {
  if (!team) return `For all of ${name}. Anyone here can run and change it.`;
  const count = team.memberCount ?? null;
  return count === null
    ? `In ${name}. Everyone in it can run and change it.`
    : `In ${name}. Its ${countMembers(count)} can run and change it.`;
}

/** Under the marketplace's button. What is added there is the person's own
 *  entry, in a team too, and goes when they leave. */
export function getAddedLine(
  { name, team }: WorkPlace,
  organizationName: string,
  role: { isOwner: boolean } | null,
) {
  const onlyYou = "Only you can run it.";
  if (team && !team.isDefault) {
    const left =
      [...name].length > LONGEST_NAME_IN_SENTENCE ? "this team" : name;
    return `${onlyYou} It's deleted if you leave ${left}.`;
  }
  // An owner can't leave.
  return role && !role.isOwner
    ? `${onlyYou} It's deleted if you leave ${organizationName}.`
    : onlyYou;
}

/** The message once it is made, such as "Saved to Design". */
export function getDoneMessage(
  verb: "Saved" | "Imported" | "Uploaded" | "Duplicated" | "Added",
  { name, team }: WorkPlace,
) {
  // What is added from the marketplace is the person's own, there too.
  return team || verb === "Added"
    ? `${verb} to ${name}`
    : `${verb} for all of ${name}`;
}
