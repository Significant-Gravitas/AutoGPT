const LONG_NAME_IN_SENTENCE = 24;

export function everyonesSentence(orgName: string) {
  const whose =
    orgName.length > LONG_NAME_IN_SENTENCE
      ? "your organization's"
      : `${orgName}'s`;
  return `Where ${whose} credits went, and your own use.`;
}

export const TEAMS_SENTENCE =
  "Where your teams' credits went, and your own use.";

export function ownSentence(orgName: string) {
  return `What your work in ${orgName} used.`;
}

export const CREDITS_CLOSING =
  "Credits pay for workflow runs and paid tools. $1 is 100 credits.";
