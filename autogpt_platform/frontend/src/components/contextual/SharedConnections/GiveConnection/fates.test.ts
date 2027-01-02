import { expect, it } from "vitest";

import type { CredentialsMetaResponse } from "@/app/api/__generated__/models/credentialsMetaResponse";

import { fatesOfGiving } from "./fates";

const GOOGLE: CredentialsMetaResponse = {
  id: "google-1",
  provider: "google",
  service: "google",
  type: "oauth2",
  title: "olivia@acme.test",
  username: "olivia@acme.test",
  scopes: ["openid"],
  host: null,
};

const team = (memberCount: number | null) => ({
  kind: "team" as const,
  id: "team-design",
  name: "Design",
  memberCount,
});
const acme = (memberCount: number | null) => ({
  kind: "organization" as const,
  id: "org-acme",
  name: "Acme",
  memberCount,
});

const IN_DESIGN = "In Design's workflows and in their own runs.";
const IN_ACME = "In any team's workflows and in their own runs.";
const JOINS = "So will anyone who joins Design, and the experts you choose";

it.each([
  [
    team(3),
    ["Priya", "Jonas"],
    undefined,
    "Priya and Jonas",
    `${IN_DESIGN} ${JOINS}.`,
  ],
  [
    team(3),
    ["Priya", "Jonas"],
    "Quinn",
    "Priya and Jonas",
    `${IN_DESIGN} ${JOINS}, starting with Quinn.`,
  ],
  [
    team(5),
    ["Priya", "Jonas", "Sam", "Lee"],
    undefined,
    "The 4 other members of Design",
    `${IN_DESIGN} ${JOINS}.`,
  ],
  // Their names couldn't be read.
  [
    team(5),
    null,
    undefined,
    "The 4 other members of Design",
    `${IN_DESIGN} ${JOINS}.`,
  ],
  [
    team(2),
    null,
    undefined,
    "The other member of Design",
    `${IN_DESIGN} ${JOINS}.`,
  ],
  [
    team(null),
    null,
    undefined,
    "The other members of Design",
    `${IN_DESIGN} ${JOINS}.`,
  ],
  [
    team(1),
    [],
    undefined,
    "Anyone who joins Design",
    `${IN_DESIGN} So will the experts you choose. You're the only one in it now.`,
  ],
  [
    team(1),
    [],
    "Quinn",
    "Quinn, Design's expert,",
    "So will anyone who joins Design, in its workflows and in their own runs, and the other experts you choose. You're the only one in it now.",
  ],
  [
    acme(12),
    null,
    undefined,
    "The 11 other members of Acme",
    `${IN_ACME} So will anyone who joins Acme, and the experts you choose.`,
  ],
  [
    acme(1),
    null,
    undefined,
    "Anyone who joins Acme",
    `${IN_ACME} So will the experts you choose. You're the only one in it now.`,
  ],
])(
  "says who will act as whoever gives it: %o, %j, %s",
  (owner, others, expertName, who, detail) => {
    const [first] = fatesOfGiving({
      connection: GOOGLE,
      owner,
      name: owner.name,
      others,
      expertName,
      email: "olivia@acme.test",
    });
    expect(first).toMatchObject({
      text: `${who} will act as you at Google`,
      detail,
    });
  },
);

it.each([
  [
    team(3),
    ["Priya", "Jonas"],
    "All 3 members of Design",
    "Nobody can read the key.",
  ],
  [
    team(1),
    [],
    "Anyone who joins Design",
    "You're the only one in it now. Nobody can read the key.",
  ],
  // How many they are isn't known.
  [team(null), null, "Everyone in Design", "Nobody can read the key."],
  [
    team(null),
    ["Priya", "Jonas"],
    "Everyone in Design",
    "Nobody can read the key.",
  ],
  [acme(null), null, "Everyone at Acme", "Nobody can read the key."],
])("says who can use a key: %o", (owner, others, who, detail) => {
  const [first] = fatesOfGiving({
    connection: { ...GOOGLE, type: "api_key" },
    owner,
    name: owner.name,
    others,
    expertName: undefined,
    email: undefined,
  });
  expect(first).toMatchObject({
    text: `${who} can use it, and the experts you choose`,
    detail,
  });
});

it.each([
  ["olivia@acme.test", "your", "you"],
  ["bot@acme.test", "its", "bot@acme.test"],
])(
  "says what a Slack sign-in reaches besides channels: %s",
  (username, your, as) => {
    const fates = fatesOfGiving({
      connection: { ...GOOGLE, provider: "mcp", service: "slack", username },
      owner: team(3),
      name: "Design",
      others: ["Priya", "Jonas"],
      expertName: undefined,
      email: "olivia@acme.test",
    });
    expect(fates[1]).toMatchObject({
      text: `They can read ${your} channels, and send messages as ${as}`,
      detail: `They can also open, edit and delete ${your} files and canvases, including ones shared privately.`,
    });
  },
);
