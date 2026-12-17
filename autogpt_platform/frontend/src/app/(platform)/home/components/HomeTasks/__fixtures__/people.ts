import type {
  HomeTaskExpertView,
  HomeTeamMemberView,
  HomeTasksView,
} from "../types";

// The prototype's team: Otto plus five Experts with managed faces.
export const otto: HomeTaskExpertView = {
  id: null,
  name: "Otto",
  role: "Head of AI",
  avatarUrl: null,
};

function expert(id: string, name: string, role: string, version = "v2.1") {
  return {
    id,
    name,
    role,
    avatarUrl: `/autogpt-characters/${version}/expert-${id}/neutral/128.webp`,
  } satisfies HomeTaskExpertView;
}

export const max = expert("max", "Max", "Sales Development Rep");
export const frankie = expert("frankie", "Frankie", "Executive Assistant");
export const remy = expert("remy", "Remy", "Email Marketing Manager");
export const jules = expert("jules", "Jules", "Social Media Manager");
export const maria = expert("maria", "Maria", "SEO Content Manager", "v1.1");

export function ready(person: HomeTaskExpertView): HomeTeamMemberView {
  return { expert: person, state: "ready" };
}

export function needsYou(
  person: HomeTaskExpertView,
  count = 1,
): HomeTeamMemberView {
  return { expert: person, state: "needs_you", count };
}

export function emptyView(overrides: Partial<HomeTasksView> = {}) {
  return {
    cards: [],
    team: [ready(otto)],
    inMotion: [],
    idea: null,
    finishedThisWeek: 0,
    finished: [],
    scheduled: [],
    starter: null,
    ...overrides,
  } satisfies HomeTasksView;
}

export const berlinList = {
  id: "fin-berlin",
  expert: max,
  title: "20 design agencies in Berlin",
  line: "Each with a named contact",
  when: "Yesterday",
};
