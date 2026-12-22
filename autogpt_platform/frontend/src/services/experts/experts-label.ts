import { Flag, useGetFlag } from "@/services/feature-flags/use-get-flag";

// Where organizations are on, "team" means a team of people in a company
// organization, so a person's AI experts are called experts there. Both
// wordings live here alone, so the rename changes or goes in one place.
const TEAM_LABELS = {
  name: "Team",
  schedulesTitle: "Team schedules",
  schedulesRunBy: "your team",
  tourBody:
    "Otto can add experts to your team to own a task from start to finish. Team shows who's on what.",
  firstExpertTip:
    "Approve this expert and they join your team to take it from here. Team shows who owns what.",
  meetButton: "Meet your team",
  planHeading: "Here's what your team does first",
  joins: { one: "joins your team", many: "join your team" },
  settingUp: "Setting up your team",
  hireFailed: "Couldn't hire your team",
};

const EXPERTS_LABELS: ExpertsLabels = {
  name: "Experts",
  schedulesTitle: "Expert schedules",
  schedulesRunBy: "an expert",
  tourBody:
    "Otto can bring in experts to own a task from start to finish. The Experts page shows who's on what.",
  firstExpertTip:
    "Approve this expert and they take it from here. The Experts page shows who owns what.",
  meetButton: "Meet your experts",
  planHeading: "Here's what your experts do first",
  joins: { one: "joins as your expert", many: "join as your experts" },
  settingUp: "Setting up your experts",
  hireFailed: "Couldn't hire your experts",
};

export type ExpertsLabels = typeof TEAM_LABELS;

export function getExpertsLabels(orgsOn: boolean): ExpertsLabels {
  return orgsOn ? EXPERTS_LABELS : TEAM_LABELS;
}

// The org switch: the rollout flag, which the server also turns on for an
// account an admin granted organizations.
export function useExpertsLabels() {
  return getExpertsLabels(useGetFlag(Flag.SHOW_ORG_SETTINGS));
}
