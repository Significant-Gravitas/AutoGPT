import { ExpertAvatarRequestCategory } from "@/app/api/__generated__/models/expertAvatarRequestCategory";

interface CategoryDetails {
  label: string;
  color: string;
  // Saved as the expert's role, so the intro reads "I'm Curie, your Researcher".
  role: string;
  // Shown as examples in the form, so they fit the area the expert works in.
  nameSuggestions: string[];
  jobTitleSuggestions: string[];
}

const CATEGORY_DETAILS: Record<ExpertAvatarRequestCategory, CategoryDetails> = {
  general: {
    label: "General",
    color: "amber-300",
    role: "Assistant",
    nameSuggestions: ["Otto", "Nova", "Juno"],
    jobTitleSuggestions: ["Executive Assistant", "Personal Assistant"],
  },
  marketing: {
    color: "orange-300",
    label: "Marketing",
    role: "Marketer",
    nameSuggestions: ["Echo", "Reach", "Nova"],
    jobTitleSuggestions: [
      "Marketing Manager",
      "Growth Marketer",
      "Content Marketer",
    ],
  },
  sales: {
    color: "amber-300",
    label: "Sales",
    role: "Sales",
    nameSuggestions: ["Pitch", "Ace", "Rain"],
    jobTitleSuggestions: [
      "Sales Development Rep",
      "Account Executive",
      "Sales Manager",
    ],
  },
  finance: {
    color: "green-300",
    label: "Finance",
    role: "Analyst",
    nameSuggestions: ["Tally", "Vector", "Sigma"],
    jobTitleSuggestions: [
      "Financial Analyst",
      "Data Analyst",
      "Business Analyst",
    ],
  },
  support: {
    color: "rose-300",
    label: "Support",
    role: "Support",
    nameSuggestions: ["Remy", "Aide", "Piper"],
    jobTitleSuggestions: [
      "Support Specialist",
      "Customer Success Manager",
      "Support Engineer",
    ],
  },
  operations: {
    color: "sky-300",
    label: "Operations",
    role: "Operations",
    nameSuggestions: ["Cadence", "Clockwork", "Scout"],
    jobTitleSuggestions: [
      "Operations Manager",
      "Executive Assistant",
      "Recruiter",
    ],
  },
  research: {
    color: "lime-300",
    label: "Research",
    role: "Researcher",
    nameSuggestions: ["Kepler", "Curie", "Juno"],
    jobTitleSuggestions: [
      "Research Analyst",
      "Market Researcher",
      "UX Researcher",
    ],
  },
  content: {
    color: "amber-300",
    label: "Content",
    role: "Writer",
    nameSuggestions: ["Quill", "Hemingway", "Ink"],
    jobTitleSuggestions: ["Content Writer", "Copywriter", "Technical Writer"],
  },
  development: {
    color: "blue-300",
    label: "Development",
    role: "Developer",
    nameSuggestions: ["Ada", "Turing", "Bit"],
    jobTitleSuggestions: [
      "Software Engineer",
      "Full-Stack Developer",
      "DevOps Engineer",
    ],
  },
};

// The role ids a `/raise?role=` link can carry; keep in step with the
// backend's RAISE_ROLES in onboarding_dump/recommend_experts.py.
const ROLE_CATEGORIES = new Map<string, ExpertAvatarRequestCategory>([
  ["marketer", "marketing"],
  ["sales", "sales"],
  ["developer", "development"],
  ["researcher", "research"],
  ["writer", "content"],
  ["analyst", "finance"],
  ["recruiter", "operations"],
  ["support", "support"],
  ["operations", "operations"],
]);

export const DEFAULT_CATEGORY: ExpertAvatarRequestCategory = "general";

// General leads, as the choice an expert starts on.
export const CATEGORY_OPTIONS = [
  DEFAULT_CATEGORY,
  ...Object.values(ExpertAvatarRequestCategory).filter(
    (id) => id !== DEFAULT_CATEGORY,
  ),
].map((id) => ({ value: id, label: CATEGORY_DETAILS[id].label }));

export function isCategory(
  value: string,
): value is ExpertAvatarRequestCategory {
  return Object.hasOwn(CATEGORY_DETAILS, value);
}

/** The color an expert in this area is saved with. */
export function colorForCategory(category: ExpertAvatarRequestCategory) {
  return CATEGORY_DETAILS[category].color;
}

export function categoryForRole(role: string | null | undefined) {
  return (role && ROLE_CATEGORIES.get(role)) || null;
}

export function roleFor(category: ExpertAvatarRequestCategory) {
  return CATEGORY_DETAILS[category].role;
}

export function nameExampleFor(category: ExpertAvatarRequestCategory) {
  return CATEGORY_DETAILS[category].nameSuggestions[0];
}

export function jobTitleExampleFor(category: ExpertAvatarRequestCategory) {
  return CATEGORY_DETAILS[category].jobTitleSuggestions[0];
}
