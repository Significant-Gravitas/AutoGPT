// Focused when the screen replaces the form, so screen readers announce it.
export const CHECK_YOUR_INBOX_HEADING_ID = "check-your-inbox-heading";

export const CHECK_YOUR_INBOX_COPY = {
  signup: {
    title: "Check your inbox",
    instruction: "Open the link in it to continue.",
    backPrompt: "Wrong address?",
    backLabel: "Start again",
  },
  login: {
    title: "Verify your email to log in",
    instruction: "Open the link in it to log in.",
    backPrompt: "Wrong account?",
    backLabel: "Back to log in",
  },
  invitation: {
    title: "Check your inbox",
    instruction:
      "Open the link in it and you'll come back here, signed in, to see your invitation.",
    backPrompt: "Wrong address?",
    backLabel: "Start again",
  },
} as const;

export type CheckYourInboxReason = keyof typeof CHECK_YOUR_INBOX_COPY;
