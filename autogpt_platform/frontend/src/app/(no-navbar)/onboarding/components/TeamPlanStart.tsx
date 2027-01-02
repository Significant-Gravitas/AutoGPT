import { AutoGPTLogo } from "@/components/atoms/AutoGPTLogo/AutoGPTLogo";
import { Button } from "@/components/atoms/Button/Button";
import { Card } from "@/components/atoms/Card/Card";
import { Text } from "@/components/atoms/Text/Text";
import { InvitationList } from "@/components/contextual/InvitationSheet/components/InvitationList";
import { InvitationSheet } from "@/components/contextual/InvitationSheet/InvitationSheet";
import { TeamPlanForm } from "@/components/contextual/StartOrganization/components/TeamPlanForm";
import type {
  CreatingState,
  WaitingPlan,
} from "@/components/contextual/StartOrganization/helpers";
import { useAuth } from "@/lib/auth/hooks/useAuth";
import { Logout03Icon } from "@hugeicons/core-free-icons";
import { useTeamPlanStart } from "./useTeamPlanStart";

interface Props {
  plan: WaitingPlan;
  isCreating: boolean;
  onCreating: (state: CreatingState) => void;
  /** An invitation was answered: an organization's plan may cover them now. */
  onAnswered: () => void;
}

// The buyer's first page when their team plan waits for an organization. Once
// they create it, onboarding starts over there, covered by the plan.
export function TeamPlanStart({
  plan,
  isCreating,
  onCreating,
  onAnswered,
}: Props) {
  const { user } = useAuth();
  const { invitations, isOpening, handleView, handleAnswered } =
    useTeamPlanStart({ onAnswered });

  return (
    <div className="flex min-h-svh w-full flex-col items-center justify-center bg-canvas px-4 py-6 md:py-16">
      <AutoGPTLogo className="mb-4 h-auto w-24 shrink-0 md:mb-6 md:w-28" />
      <div className="flex w-full max-w-[26.75rem] flex-col">
        {invitations.length > 0 ? (
          <div className="mb-3 flex flex-col gap-4">
            <div className="rounded-lg bg-surface">
              <InvitationList
                invitations={invitations}
                onPick={handleView}
                isAside
                isDisabled={isCreating}
              />
            </div>
            <Text variant="small" tone="muted">
              Or start your own
            </Text>
          </div>
        ) : null}
        <Card size="page">
          <div className="flex flex-col gap-5">
            <div className="flex flex-col gap-1">
              {user?.email ? (
                <Text variant="small" tone="muted" className="break-words">
                  Set up by AutoGPT for {user.email}
                </Text>
              ) : null}
              <Text variant="h3" as="h1" className="text-balance">
                Your team plan is ready
              </Text>
            </div>
            <TeamPlanForm
              plan={plan}
              onCreating={onCreating}
              isDisabled={isOpening}
            />
          </div>
        </Card>
        <div className="mt-2 md:absolute md:bottom-6 md:left-6 md:mt-0">
          <Button
            as="NextLink"
            href="/logout"
            variant="toggle"
            size="xs"
            shape="sharp"
            leadingIcon={Logout03Icon}
          >
            Log out
          </Button>
        </div>
      </div>
      <InvitationSheet isNewAccount onDone={handleAnswered} />
    </div>
  );
}
