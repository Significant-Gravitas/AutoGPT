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

function isLongName(name: string) {
  return [...name].length > LONGEST_NAME_IN_SENTENCE;
}

const ADMINS_CHANGE_IT = "The owner and admins can change it.";

/** Under the button: who gets what it makes. */
export function getActionLine(
  action: TeamAction,
  { name, team, isKeptByAdmins }: WorkPlace,
  organizationMemberCount: number,
) {
  if (action === "folder") {
    return `Your own folder, kept with the workflows in ${name}.`;
  }
  if (action === "schedule") {
    return `Your own schedule, kept with the workflows in ${name}.`;
  }
  // The workflow it is copied from stays as it is.
  const made = action === "duplicate" ? "the duplicate" : "it";
  const may = `can run and change ${made}.`;
  if (!team) {
    if (organizationMemberCount === 1) {
      const alone = `You're the only one at ${name} so far. Everyone who joins`;
      return isKeptByAdmins ? `${alone} can run ${made}.` : `${alone} ${may}`;
    }
    const everyone = `All ${organizationMemberCount} members of ${name}`;
    return isKeptByAdmins
      ? `${everyone} can run ${made}. ${ADMINS_CHANGE_IT}`
      : `${everyone} ${may}`;
  }
  const count = team.memberCount ?? null;
  if (count === null) return `Everyone in ${name} ${may}`;
  if (count === 1) {
    return isLongName(name)
      ? `${name}: you're the only one in it so far.`
      : `You're the only one in ${name} so far. Everyone who joins ${may}`;
  }
  return isLongName(name)
    ? `${name}: its ${count} members ${may}`
    : `The ${count} members of ${name} ${may}`;
}

/** Under the button of a workflow that has its place already. */
export function getSavedLine({ name, team, isKeptByAdmins }: WorkPlace) {
  if (!team) {
    return isKeptByAdmins
      ? `For all of ${name}. Anyone here can run it. ${ADMINS_CHANGE_IT}`
      : `For all of ${name}. Anyone here can run and change it.`;
  }
  const count = team.memberCount ?? null;
  if (count === 1) return `In ${name}. You're the only one in it so far.`;
  return count === null
    ? `In ${name}. Everyone in it can run and change it.`
    : `In ${name}. Its ${count} members can run and change it.`;
}

/** Of a workflow added from the marketplace. It is the person's own entry, in
 *  a team too, and goes when they leave. */
export function getAddedLine(
  { name, team }: WorkPlace,
  organizationName: string,
  role: { isOwner: boolean } | null,
) {
  const onlyYou = "Only you can run it.";
  if (team && !team.isDefault) {
    const left = isLongName(name) ? "this team" : name;
    return `${onlyYou} It's deleted if you leave ${left}.`;
  }
  // An owner can't leave.
  return role && !role.isOwner
    ? `${onlyYou} It's deleted if you leave ${organizationName}.`
    : onlyYou;
}

/** The message once it is made, such as "Saved to Design". */
export function getDoneMessage(
  verb: "Saved" | "Imported" | "Uploaded" | "Duplicated",
  { name, team }: WorkPlace,
) {
  return team ? `${verb} to ${name}` : `${verb} for all of ${name}`;
}

/** The message once a workflow is added from the marketplace. */
export function getAddedMessage({ name, team }: WorkPlace) {
  const added = "Added to your workflows";
  if (!team) return added;
  return `${added} in ${isLongName(name) ? "this team" : name}`;
}
