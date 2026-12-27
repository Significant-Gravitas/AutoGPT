// The one piece of Linked Roles metadata the app registers. The GitHub Linked
// role requires it, and the Worker writes it once, when a member links.
// scripts/register-metadata.ts registers it with Discord.
export const BADGE_METADATA_KEY = "github_linked";

export const BADGE_METADATA = [
  {
    key: BADGE_METADATA_KEY,
    name: "GitHub linked",
    description: "Linked a GitHub account at roles.agpt.co",
    // BOOLEAN_EQUAL
    type: 7,
  },
];
