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

const AUTH = "https://www.googleapis.com/auth/";

/** What our steps do with each permission they ask for: "sending", said with
 *  "in Gmail". */
export const GOOGLE_PERMISSIONS: Readonly<Record<string, readonly string[]>> = {
  [`${AUTH}gmail.readonly`]: ["reading"],
  [`${AUTH}gmail.send`]: ["sending"],
  [`${AUTH}gmail.labels`]: ["listing labels"],
  [`${AUTH}gmail.modify`]: ["drafting", "labelling"],
  [`${AUTH}drive.file`]: ["working with files"],
  [`${AUTH}calendar.readonly`]: ["seeing events"],
  [`${AUTH}calendar`]: ["changing events"],
};

type Connection = Pick<
  SharedCredentialMeta,
  "id" | "provider" | "type" | "scopes"
>;

/** What is missing of one part of Google: all of it, or some of what is
 *  needed. */
export interface MissingPart {
  /** "Google Calendar", or "sending in Gmail". */
  name: string;
  /** The same after "without": "Calendar", "sending in Gmail". */
  short: string;
  isWhole: boolean;
  /** "Google Calendar", also where only changing events there is missing. */
  service: string;
  scopes: string[];
}

interface Whose {
  /** Whom they act as: "you", or the account. */
  as: string;
  your: string;
}

// Who signed in, which every sign-in says.
const IDENTITY = new Set([
  "openid",
  "email",
  "profile",
  `${AUTH}userinfo.email`,
  `${AUTH}userinfo.profile`,
]);

/** What somebody can do with a Google account, by what it allows: "They can
 *  read your mail, and see your calendar". Never less than the truth: all of
 *  it where the connection doesn't say, or allows something not known here. */
export function whatGoogleAllows(
  scopes: string[] | null,
  { as, your }: Whose,
): { text: string; detail?: string } | null {
  const isKnown = scopes?.every(
    (scope) => IDENTITY.has(scope) || scope in GOOGLE_PERMISSIONS,
  );
  const allows = (...names: string[]) =>
    !isKnown || names.some((name) => scopes?.includes(`${AUTH}${name}`));
  // Google lets whoever may draft and label read and send as well.
  const reads = allows("gmail.readonly", "gmail.modify");
  const sends = allows("gmail.send", "gmail.modify");
  const mail = reads
    ? `${sends ? "read and send" : "read"} ${your} mail`
    : sends
      ? `send mail as ${as}`
      : allows("gmail.labels")
        ? `see and change the labels in ${your} mail`
        : null;
  const calendar = allows("calendar")
    ? `change ${your} calendar`
    : allows("calendar.readonly")
      ? `see ${your} calendar`
      : null;
  const done = [mail, calendar].filter(Boolean).join(", and ");
  const hasDrive = allows("drive.file");
  if (done)
    return {
      text: `They can ${done}`,
      detail: hasDrive
        ? `In ${your} Drive they can open and edit the files picked or made here.`
        : undefined,
    };
  return hasDrive
    ? {
        text: `They can open and edit the files picked or made here in ${your} Drive`,
      }
    : null;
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
 *  and " · without sending in Gmail" where workflows that wait need that. */
export function withoutWhat(
  connection: Connection,
  workflows: ExpertWorkflowRef[] = [],
) {
  const allowed = allowedBy(connection);
  if (!allowed) return "";
  const needed = missingFrom(allowed, scopesNeeded(workflows));
  const without = [
    ...GOOGLE_SERVICES.filter((part) => allowsNothing(allowed, part)).map(
      shortName,
    ),
    // Last, or "sending in Gmail, Drive" would read as sending in both.
    ...needed.filter(({ isWhole }) => !isWhole).map(({ short }) => short),
  ];
  return without.length > 0 ? ` · without ${NAMES.format(without)}` : "";
}

/** Workflows that wait, for what the connection that comes nearest lacks. */
export interface Gap {
  /** Whose connection that is: several can be to Google. */
  connectionID: string;
  workflows: ExpertWorkflowRef[];
  parts: MissingPart[];
}

/** A workflow runs with one connection to Google for all its steps, which has
 *  to allow by name everything they ask for (`find_matching_credential` in
 *  copilot/tools/utils.py). Two that allow a half each don't make one. So each
 *  workflow is served by a single one of these, or it waits. Nothing without
 *  any, or where it isn't known: Google itself is missing then, or nothing can
 *  be said. */
export function gapsIn(
  workflows: ExpertWorkflowRef[],
  connections: Connection[],
): Gap[] {
  // None of our steps runs with a key there.
  const google = connections.filter(
    ({ provider, type }) => provider === GOOGLE_PROVIDER && type === "oauth2",
  );
  const known = google.flatMap((connection) => {
    const allowed = allowedBy(connection);
    return allowed ? [{ id: connection.id, allowed }] : [];
  });
  if (known.length < google.length) return [];
  const gaps = new Map<string, ExpertWorkflowRef[]>();
  for (const workflow of workflows) {
    const needed = scopesNeeded([workflow]);
    const [nearest] = known
      .map(({ id, allowed }) => ({
        id,
        lacks: lacking(allowed, needed).length,
      }))
      .sort((a, b) => a.lacks - b.lacks);
    if (nearest?.lacks)
      gaps.set(nearest.id, [...(gaps.get(nearest.id) ?? []), workflow]);
  }
  return known.flatMap(({ id, allowed }) => {
    const waiting = gaps.get(id);
    return waiting
      ? [
          {
            connectionID: id,
            workflows: waiting,
            parts: missingFrom(allowed, scopesNeeded(waiting)),
          },
        ]
      : [];
  });
}

/** Whether a workflow that waits could run with this one. */
export function wouldServe(connection: Connection, gaps: Gap[]) {
  const allowed = allowedBy(connection);
  return gaps.some(({ workflows }) =>
    workflows.some(
      (workflow) =>
        allowed && lacking(allowed, scopesNeeded([workflow])).length === 0,
    ),
  );
}

/** What the workflows that wait need and this one doesn't allow. */
export function lackingFor(connection: Connection, gaps: Gap[]) {
  return missingFrom(
    allowedBy(connection) ?? [],
    scopesNeeded(gaps.flatMap(({ workflows }) => workflows)),
  );
}

/** "Google Drive", "sending in Gmail", each once. What is missing as a whole
 *  somewhere is named as a whole. */
export function namesOf(parts: MissingPart[]) {
  const whole = new Set(
    parts.filter(({ isWhole }) => isWhole).map(({ service }) => service),
  );
  const named = parts.filter(
    ({ isWhole, service }) => isWhole || !whole.has(service),
  );
  return [...new Set(named.map(({ name }) => name))];
}

/** "Drive and Calendar", "sending in Gmail". */
export function namePartsInSentence(parts: MissingPart[]) {
  return NAMES.format(parts.map(({ short }) => short));
}

function missingFrom(allowed: string[], needed: string[]): MissingPart[] {
  const missing = lacking(allowed, needed);
  const parts = GOOGLE_SERVICES.flatMap((part) => {
    const scopes = part.scopes.filter((scope) => missing.includes(scope));
    if (scopes.length === 0) return [];
    if (allowsNothing(allowed, part))
      return [
        {
          name: part.name,
          short: shortName(part),
          isWhole: true,
          service: part.name,
          scopes,
        },
      ];
    const doing = NAMES.format(
      scopes.flatMap((scope) => GOOGLE_PERMISSIONS[scope] ?? []),
    );
    const name = `${doing} in ${shortName(part)}`;
    return [{ name, short: name, isWhole: false, service: part.name, scopes }];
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

function lacking(allowed: string[], needed: string[]) {
  return needed.filter((scope) => !allowed.includes(scope));
}

/** Null for what isn't a sign-in to Google, or doesn't say. */
function allowedBy({ provider, type, scopes }: Connection) {
  return provider === GOOGLE_PROVIDER && type === "oauth2" ? scopes : null;
}
