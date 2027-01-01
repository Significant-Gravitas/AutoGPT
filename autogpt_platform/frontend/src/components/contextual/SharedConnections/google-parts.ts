import type { ExpertWorkflowRef } from "@/app/api/__generated__/models/expertWorkflowRef";
import type { SharedCredentialMeta } from "@/app/api/__generated__/models/sharedCredentialMeta";
import {
  GOOGLE_PROVIDER,
  GOOGLE_SERVICES,
  type GoogleService,
} from "@/lib/google-access";

// Google lets people allow Gmail and leave out Calendar. The other services
// have no such parts: whoever signs in allows all that was asked for.

/** "Gmail, Drive and Calendar". */
export const NAMES = new Intl.ListFormat("en-GB", { type: "conjunction" });

interface Permission {
  /** What our steps do with it: "sending", said with "in Gmail". */
  doing: readonly string[];
  /** What Google allows with it as well. */
  covers?: readonly string[];
}

const AUTH = "https://www.googleapis.com/auth/";

/** Every permission our Google steps ask for. */
export const GOOGLE_PERMISSIONS: Readonly<Record<string, Permission>> = {
  [`${AUTH}gmail.readonly`]: { doing: ["reading"] },
  [`${AUTH}gmail.send`]: { doing: ["sending"] },
  [`${AUTH}gmail.labels`]: { doing: ["listing labels"] },
  [`${AUTH}gmail.modify`]: {
    doing: ["drafting", "labelling"],
    covers: [
      `${AUTH}gmail.readonly`,
      `${AUTH}gmail.send`,
      `${AUTH}gmail.labels`,
    ],
  },
  [`${AUTH}drive.file`]: { doing: ["working with files"] },
  [`${AUTH}calendar.readonly`]: { doing: ["seeing events"] },
  [`${AUTH}calendar`]: {
    doing: ["changing events"],
    covers: [`${AUTH}calendar.readonly`],
  },
};

type Connection = Pick<SharedCredentialMeta, "provider" | "type" | "scopes">;

/** What is missing of one part of Google: all of it, or some of what is
 *  needed. */
export interface MissingPart {
  /** "Google Calendar", or "sending in Gmail". */
  name: string;
  /** The same after "without": "Calendar", "sending in Gmail". */
  short: string;
  isWhole: boolean;
  scopes: string[];
}

/** "Gmail, Drive and Calendar": the parts that these scopes are for. */
export function namePartsOf(scopes: string[]) {
  return NAMES.format(
    GOOGLE_SERVICES.filter((part) =>
      part.scopes.some((scope) => scopes.includes(scope)),
    ).map(shortName),
  );
}

/** " · without Calendar", for a sign-in to Google that allows nothing there,
 *  and " · without sending in Gmail" where the workflows need that. */
export function withoutWhat(
  connection: Connection,
  workflows: ExpertWorkflowRef[] = [],
) {
  const allowed = allowedBy(connection);
  if (!allowed) return "";
  const needed = missingFrom(allowed, scopesNeeded(workflows));
  const without = GOOGLE_SERVICES.flatMap((part) =>
    allowsNothing(allowed, part)
      ? [shortName(part)]
      : needed.filter(({ scopes }) => isOf(part, scopes)).map((p) => p.short),
  );
  return without.length > 0 ? ` · without ${NAMES.format(without)}` : "";
}

/** What the workflows need of Google that none of these connections allows.
 *  Nothing without any, or where it isn't known: Google itself is missing
 *  then, or nothing can be said. */
export function missingParts(
  workflows: ExpertWorkflowRef[],
  connections: Connection[],
): MissingPart[] {
  const known = connections
    .filter(({ provider }) => provider === GOOGLE_PROVIDER)
    .map(allowedBy);
  if (known.length === 0 || known.some((scopes) => !scopes)) return [];
  return missingFrom(
    known.flatMap((scopes) => scopes ?? []),
    scopesNeeded(workflows),
  );
}

/** The workflows that wait for one of these parts. */
export function waitingForParts(
  workflows: ExpertWorkflowRef[],
  parts: MissingPart[],
) {
  const scopes = parts.flatMap((part) => part.scopes);
  return workflows.filter((workflow) =>
    scopesNeeded([workflow]).some((scope) => scopes.includes(scope)),
  );
}

/** "Google Drive and Google Calendar", "sending in Gmail". */
export function nameParts(parts: MissingPart[]) {
  return NAMES.format(parts.map(({ name }) => name));
}

/** "Drive and Calendar", "sending in Gmail". */
export function namePartsInSentence(parts: MissingPart[]) {
  return NAMES.format(parts.map(({ short }) => short));
}

function missingFrom(allowed: string[], needed: string[]): MissingPart[] {
  const missing = needed.filter((scope) => !allowed.includes(scope));
  const parts = GOOGLE_SERVICES.flatMap((part) => {
    const scopes = part.scopes.filter((scope) => missing.includes(scope));
    if (scopes.length === 0) return [];
    if (allowsNothing(allowed, part))
      return [
        { name: part.name, short: shortName(part), isWhole: true, scopes },
      ];
    const doing = NAMES.format(
      scopes.flatMap((scope) => GOOGLE_PERMISSIONS[scope]?.doing ?? []),
    );
    const name = `${doing} in ${shortName(part)}`;
    return [{ name, short: name, isWhole: false, scopes }];
  });
  // "Google Calendar and sending in Gmail", so that "in Gmail" ends it.
  return parts.sort((a, b) => Number(b.isWhole) - Number(a.isWhole));
}

function allowsNothing(allowed: string[], part: GoogleService) {
  return !isOf(part, allowed);
}

function isOf(part: GoogleService, scopes: string[]) {
  return part.scopes.some((scope) => scopes.includes(scope));
}

function shortName({ name }: GoogleService) {
  return name.replace(/^Google /, "");
}

function scopesNeeded(workflows: ExpertWorkflowRef[]) {
  return workflows.flatMap(
    ({ integration_scopes: scopes }) => scopes?.[GOOGLE_PROVIDER] ?? [],
  );
}

/** What it allows, with what that covers. Null for what isn't a sign-in to
 *  Google, or doesn't say. */
function allowedBy({ provider, type, scopes }: Connection) {
  if (provider !== GOOGLE_PROVIDER || type !== "oauth2" || !scopes) return null;
  return scopes.flatMap((scope) => [
    scope,
    ...(GOOGLE_PERMISSIONS[scope]?.covers ?? []),
  ]);
}
