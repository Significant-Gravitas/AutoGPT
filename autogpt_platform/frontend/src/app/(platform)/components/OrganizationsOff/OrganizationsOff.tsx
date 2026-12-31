import {
  Building03Icon,
  Home03Icon,
  UserGroupIcon,
} from "@hugeicons/core-free-icons";

import { Button } from "@/components/atoms/Button/Button";
import { Icon } from "@/components/atoms/Icon/Icon";
import { Text } from "@/components/atoms/Text/Text";
import { useAuth } from "@/lib/auth/hooks/useAuth";
import { ImpersonationState } from "@/lib/impersonation";
import { useSignOutAndReturn } from "@/lib/auth/hooks/useSignOutAndReturn";

import { ClosedDoor } from "../ClosedDoor/ClosedDoor";

const PAGES = {
  teams: {
    as: "main",
    icon: UserGroupIcon,
    title: "Teams are part of organizations",
    sentence:
      "Organizations aren't switched on for this account, so this page can't open. If a colleague sent you the link, ask them to invite you. An invitation switches organizations on for you.",
  },
  settings: {
    as: "div",
    icon: Building03Icon,
    title: "Organizations aren't switched on for this account",
    sentence:
      "This is where a company's organization is managed. If a colleague sent you the link, ask them to invite you. An invitation switches organizations on for you.",
  },
} as const;

interface Props {
  page: keyof typeof PAGES;
}

/** An organization's page, opened by an account that organizations are
 *  switched off for. */
export function OrganizationsOff({ page }: Props) {
  const { user } = useAuth();
  const { isSigningOut, signOutAndReturn } = useSignOutAndReturn();

  return (
    <ClosedDoor
      {...PAGES[page]}
      action={
        <Button
          as="NextLink"
          href="/home"
          leftIcon={<Icon icon={Home03Icon} size={18} />}
        >
          Go to Home
        </Button>
      }
      // Staff acting as somebody else are signed in as themselves: their own
      // address says nothing here, and signing out would end their session.
      foot={
        ImpersonationState.get() ? null : (
          <>
            {user?.email ? (
              <Text
                variant="small"
                tone="secondary"
                className="min-w-0 break-words"
              >
                Signed in as {user.email}.
              </Text>
            ) : null}
            <Button
              variant="link"
              size="inline-xs"
              loading={isSigningOut}
              onClick={() => void signOutAndReturn()}
            >
              Not you? Sign out
            </Button>
          </>
        )
      }
    />
  );
}
