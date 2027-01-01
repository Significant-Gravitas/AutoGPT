import type { Meta, StoryObj } from "@storybook/nextjs";

import { getGetFeatureFlagsMockHandler200 } from "@/app/api/__generated__/endpoints/feature-flags/feature-flags.msw";
import { useAuthStore } from "@/lib/auth/hooks/useAuthStore";
import type { User } from "@/lib/auth/types";
import { type Org, useOrgTeamStore } from "@/services/org-team/store";
import { AccountMenuButton } from "./AccountMenuButton";

const ACME: Org = {
  id: "org-acme",
  name: "Acme",
  slug: "acme",
  avatarUrl: null,
  isPersonal: false,
  memberCount: 12,
};
const LONG_NAME: Org = {
  ...ACME,
  id: "org-long",
  name: "Northwind Research and Development",
};
const OWN: Org = {
  ...ACME,
  id: "org-own",
  name: "sam's organization",
  isPersonal: true,
  memberCount: 1,
};

function openPlace({ id }: Org, orgs = [OWN, ACME, LONG_NAME]) {
  return () => {
    useOrgTeamStore.setState({
      activeOrgID: id,
      personalOrgID: OWN.id,
      orgs,
      isLoaded: true,
    });
    return () => {
      useOrgTeamStore.setState(useOrgTeamStore.getInitialState());
    };
  };
}

const STORY_USER: User = {
  id: "story-user",
  email: "sam@example.com",
  role: "authenticated",
  user_metadata: {},
};

interface Args {
  personName: string;
  /** As in the rail the sidebar folds to. */
  isFolded: boolean;
  /** What the dot stands for, in words. */
  news: string | null;
}

const meta: Meta<Args> = {
  title: "Layout/Navbar/AccountMenuButton",
  args: { personName: "Sam Rivera", isFolded: false, news: null },
  parameters: {
    layout: "centered",
    msw: {
      handlers: [
        getGetFeatureFlagsMockHandler200({
          flags: { SHOW_ORG_SETTINGS: true },
          configured: true,
        }),
      ],
    },
  },
  // The flags are asked for once somebody is signed in.
  beforeEach() {
    useAuthStore.setState({
      user: STORY_USER,
      hasLoadedUser: true,
      isUserLoading: false,
    });
    return () => {
      useAuthStore.setState({ user: null, hasLoadedUser: false });
    };
  },
  render: ({ personName, isFolded, news }) => (
    <div
      className="group flex w-48 bg-shell p-4"
      data-collapsible={isFolded ? "icon" : ""}
    >
      <AccountMenuButton
        person={{ name: personName, handle: "sam" }}
        news={news}
      />
    </div>
  ),
};

export default meta;
type Story = StoryObj<Args>;

export const InAnOrganization: Story = { beforeEach: openPlace(ACME) };

export const InYourOwnPlace: Story = { beforeEach: openPlace(OWN) };

export const InNoOrganization: Story = { beforeEach: openPlace(OWN, [OWN]) };

export const AnInvitationWaits: Story = {
  args: { news: "An invitation is waiting." },
  beforeEach: openPlace(ACME),
};

export const LongNames: Story = {
  args: { personName: "Maximiliana Featherstonehaugh" },
  beforeEach: openPlace(LONG_NAME),
};

export const Folded: Story = {
  args: { isFolded: true },
  beforeEach: openPlace(ACME),
};
