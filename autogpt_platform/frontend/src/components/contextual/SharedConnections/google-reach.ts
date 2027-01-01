// What somebody can do with a Google account, for the person who gives it away.
// Our steps ask for a few permissions; an account can allow more, from what they
// asked for in the past and what Google adds of earlier sign-ins. So whatever
// isn't known here is said too: never less than the truth.

const AUTH = "https://www.googleapis.com/auth/";
const ALL_OF_GMAIL = "https://mail.google.com/";

// Who signed in, which every sign-in says.
const IDENTITY = [
  "openid",
  "email",
  "profile",
  `${AUTH}userinfo.email`,
  `${AUTH}userinfo.profile`,
];

const SAID = [
  ...[
    ...["gmail.readonly", "gmail.send", "gmail.modify"],
    ...["gmail.compose", "gmail.labels"],
    ...["calendar", "calendar.readonly"],
    ...["calendar.events", "calendar.events.readonly"],
    ...["drive", "drive.readonly", "drive.file"],
    ...["spreadsheets", "spreadsheets.readonly"],
    ...["documents", "documents.readonly"],
  ].map((name) => `${AUTH}${name}`),
  ALL_OF_GMAIL,
  ...IDENTITY,
];

// What reaches a product in another way than our steps ask for.
const OTHERWISE: Readonly<Record<string, readonly string[]>> = {
  Gmail: [ALL_OF_GMAIL, `${AUTH}gmail.compose`],
  "Google Drive": [`${AUTH}drive`, `${AUTH}drive.readonly`],
  "Google Calendar": [
    `${AUTH}calendar.events`,
    `${AUTH}calendar.events.readonly`,
  ],
};

/** Whether the account reaches a product by a permission none of our steps asks
 *  for, so that it isn't "without" it. */
export function isReachedOtherwise(product: string, scopes: string[]) {
  return (OTHERWISE[product] ?? []).some((scope) => scopes.includes(scope));
}

interface Whose {
  /** Whom they act as: "you", or the account. */
  as: string;
  your: string;
}

interface Line {
  line: string;
  /** The same where nothing else comes before it. */
  title: string;
}

/** "They can read your mail, and see your calendar", with everything else the
 *  account allows in `detail`. Null for a sign-in that only says who it is. */
export function whatGoogleAllows(
  scopes: string[] | null,
  { as, your }: Whose,
): { text: string; detail?: string } | null {
  if (!scopes || scopes.length === 0)
    return {
      text: "We can't tell what this account allows",
      detail: `They may be able to do everything in it: read, send and delete ${your} mail, change ${your} calendar, and open, edit and delete every file in ${your} Drive.`,
    };
  const allowed = new Set(scopes);
  const allows = (...names: string[]) =>
    names.some((name) => allowed.has(`${AUTH}${name}`));
  const mailAndCalendar = [
    inMail(allows, allowed.has(ALL_OF_GMAIL), { as, your }),
    inCalendar(allows, your),
  ]
    .filter(Boolean)
    .join(", and ");
  const canTrash = allows("gmail.modify") && !allowed.has(ALL_OF_GMAIL);
  const further = [
    ...(canTrash
      ? [
          {
            line: `They can move ${your} mail to the trash.`,
            title: `They can move ${your} mail to the trash`,
          },
        ]
      : []),
    ...inDrive(allows, your),
    ...(scopes.every((scope) => SAID.includes(scope))
      ? []
      : [
          {
            line: "They can also do things at Google that aren't listed here.",
            title: "They can do things at Google that aren't listed here",
          },
        ]),
  ];
  const text = mailAndCalendar
    ? `They can ${mailAndCalendar}`
    : further.shift()?.title;
  if (!text) return null;
  return {
    text,
    detail: further.map(({ line }) => line).join(" ") || undefined,
  };
}

type Allows = (...names: string[]) => boolean;

function inMail(allows: Allows, isAll: boolean, { as, your }: Whose) {
  if (isAll) return `read, send and delete ${your} mail`;
  // Google lets whoever may draft and label read and send as well.
  const reads = allows("gmail.readonly", "gmail.modify");
  const sends = allows("gmail.send", "gmail.modify", "gmail.compose");
  if (reads) return `${sends ? "read and send" : "read"} ${your} mail`;
  if (sends) return `send mail as ${as}`;
  return allows("gmail.labels")
    ? `see and change the labels in ${your} mail`
    : null;
}

function inCalendar(allows: Allows, your: string) {
  if (allows("calendar", "calendar.events")) return `change ${your} calendar`;
  return allows("calendar.readonly", "calendar.events.readonly")
    ? `see ${your} calendar`
    : null;
}

function inDrive(allows: Allows, your: string): Line[] {
  const all = (doing: string) => ({
    line: `In ${your} Drive they can ${doing} every file.`,
    title: `They can ${doing} every file in ${your} Drive`,
  });
  // The whole of it covers everything below.
  if (allows("drive")) return [all("open, edit and delete")];

  const opensAll = allows("drive.readonly");
  const lines: Line[] = [];
  if (opensAll && allows("drive.file"))
    lines.push({
      line: `In ${your} Drive they can open every file, and edit and delete the ones picked or made here.`,
      title: `They can open every file in ${your} Drive, and edit and delete the ones picked or made here`,
    });
  else if (opensAll) lines.push(all("open"));
  else if (allows("drive.file"))
    lines.push({
      line: `In ${your} Drive they can open, edit and delete the files picked or made here.`,
      title: `They can open, edit and delete the files picked or made here in ${your} Drive`,
    });

  const kinds = [
    { name: "Sheets", scope: "spreadsheets" },
    { name: "Docs", scope: "documents" },
  ];
  const edited = kinds.filter(({ scope }) => allows(scope));
  const opened = opensAll
    ? []
    : kinds.filter(
        ({ scope }) => !allows(scope) && allows(`${scope}.readonly`),
      );
  for (const [doing, found] of [
    ["open and edit", edited],
    ["open", opened],
  ] as const) {
    if (found.length === 0) continue;
    const names = found.map(({ name }) => name).join(" and ");
    const title = `They can ${doing} all ${your} Google ${names}`;
    lines.push({ line: `${title}.`, title });
  }
  return lines;
}
