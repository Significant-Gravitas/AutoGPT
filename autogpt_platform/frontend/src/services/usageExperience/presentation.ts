import { formatTierLabel } from "@/app/(platform)/copilot/components/usageHelpers";
import {
  formatResumeTime,
  formatTrialDate,
  formatTrialStartDescription,
  type UsageExperience,
} from "./helpers";
import { formatPaymentDue } from "./payment";

const TEAM_USAGE_NOTE =
  "Your organization's plan sets this limit. Its owner, admins and billing managers can ask AutoGPT for more.";

// In a chat of an organization the person can't work in any more, where no
// plan, payment or retry of theirs would help.
export const LOST_ORGANIZATION_NOTE =
  "This chat belongs to that organization, so you can't send anything new here.";

export function usagePresentation(
  experience: UsageExperience,
  usageMultiplier?: number,
) {
  const { tier, window, offersUpgrade, isActiveTrial } = experience;
  if (experience.inactiveTrialStatus) {
    const canceled = experience.inactiveTrialStatus === "canceled";
    const payment = experience.inactiveTrialStatus === "payment_failed";
    const title = payment
      ? "Your payment didn’t go through"
      : canceled
        ? "Your trial was canceled"
        : "Your trial has ended";
    return {
      eyebrow: payment
        ? "Payment needs attention"
        : canceled
          ? "Free trial · Canceled"
          : "Free trial · Ended",
      title,
      noticeTitle: title,
      description: payment
        ? (formatPaymentDue(experience.payment)?.description ??
          "Review your billing details to continue. Your chats, workflows and results are saved.")
        : canceled
          ? "Your trial won’t turn into a paid subscription. Your chats, workflows and results are saved whenever you’re ready to choose a plan."
          : "Your chats, workflows and results are saved. Choose a plan to keep going.",
      supportLabel: "Contact support",
      secondary: "Back to my work",
      trialSpent: false,
      teamNote: null,
    };
  }
  if (experience.needsTeamPlan) {
    const title = "Your organization needs an active plan";
    return {
      eyebrow: "No active plan",
      title,
      noticeTitle: title,
      description:
        "Its owner, admins and billing managers can contact AutoGPT to start or renew one. Your chats, workflows and results are saved.",
      supportLabel: "Contact support",
      secondary: "Back to my work",
      trialSpent: false,
      teamNote: null,
    };
  }
  if (experience.needsPlan) {
    const title = "Sending needs an active plan";
    return {
      eyebrow: "No active plan",
      title,
      noticeTitle: title,
      description:
        "Choose a plan to continue. Your chats, workflows and results are saved.",
      supportLabel: "Contact us",
      secondary: "Back to my work",
      trialSpent: false,
      teamNote: null,
    };
  }
  const trialSpent = isActiveTrial && window === "trial";
  const windowLabel = window === "weekly" ? "Weekly" : "Daily";
  const trialDate = formatTrialDate(experience.trialEndsAt);
  const resumeTime = formatResumeTime(experience.resetsAt);
  const resume = resumeTime
    ? `You can continue ${resumeTime}`
    : "You can continue when your allowance refreshes";
  const title = trialSpent
    ? "You’ve used your trial allowance"
    : !offersUpgrade
      ? resume
      : window === "weekly"
        ? "You’ve hit this week’s limit"
        : "You’ve hit today’s limit";
  return {
    eyebrow: `${formatTierLabel(tier) ?? "Your plan"} · ${trialSpent ? "Trial allowance used" : `${windowLabel.toLowerCase()} usage reached`}`,
    title,
    noticeTitle: title,
    description: trialSpent
      ? experience.freshProUsage
        ? formatTrialStartDescription(experience.trialEndsAt)
        : "Choose your next plan to continue. Your chats, workflows and results are saved."
      : !offersUpgrade
        ? "Your chats, workflows and results are saved."
        : !experience.resetsAt
          ? "Choose a plan to continue. Your chats, workflows and results are saved."
          : tier === "PRO"
            ? `${resume}, or upgrade to Max for ${usageMultiplier ? `${usageMultiplier} times the usage` : "more usage"}.`
            : `${resume}, or ${tier === "BASIC" ? "upgrade to Pro" : "start Pro"}.`,
    supportLabel:
      tier === "ENTERPRISE"
        ? "Contact your account team"
        : tier === "BUSINESS"
          ? "Contact support"
          : "Contact us",
    secondary: trialSpent
      ? experience.freshProUsage && trialDate
        ? `Wait until ${trialDate}`
        : "Back to my work"
      : experience.resetsAt
        ? "Wait for reset"
        : "Back to my work",
    trialSpent,
    // In place of the upgrade a person would be offered.
    teamNote:
      experience.isTeamPlan && tier !== "NO_TIER" ? TEAM_USAGE_NOTE : null,
  };
}
