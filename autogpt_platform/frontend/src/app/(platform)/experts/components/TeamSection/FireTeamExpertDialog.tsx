import { useListTeamExpertRoutines } from "@/app/api/__generated__/endpoints/experts/experts";
import type { TeamExpert } from "@/app/api/__generated__/models/teamExpert";
import { okData } from "@/app/api/helpers";
import { Button } from "@/components/atoms/Button/Button";
import { Text } from "@/components/atoms/Text/Text";
import { getTenantRequestInit } from "@/components/contextual/TeamPicker/helpers";
import { Dialog } from "@/components/molecules/Dialog/Dialog";
import { nameInSentence } from "@/components/molecules/TeamRow/helpers";
import type { Team } from "@/services/org-team/store";
import {
  FireExpertFooter,
  FireLine,
} from "../FireExpertDialog/FireExpertDialogSections";
import type { TeamExpertActions } from "@/services/experts/useTeamExpertActions";

interface Props {
  expert: TeamExpert;
  team: Pick<Team, "name" | "memberCount">;
  actions: TeamExpertActions;
}

export function FireTeamExpertDialog({ expert, team, actions }: Props) {
  const {
    data: routineCount,
    isLoading,
    isError,
    refetch,
  } = useListTeamExpertRoutines(
    expert.organization_id,
    expert.team_id,
    expert.id,
    {
      query: {
        enabled: actions.isFireOpen,
        select: (response) =>
          okData(response)?.routines.filter(({ enabled }) => enabled).length,
      },
      request: getTenantRequestInit(expert.organization_id, null),
    },
  );
  const { name } = expert;
  const teamName = nameInSentence(team.name);
  const count = team.memberCount ?? 0;

  return (
    <Dialog
      variant="compact"
      controlled={{
        isOpen: actions.isFireOpen,
        set: (isOpen) => {
          if (!isOpen && !actions.isFiring) actions.closeFire();
        },
      }}
      styling={{ maxWidth: "30rem" }}
      title={`Fire ${name}?`}
    >
      <Dialog.Content>
        <div className="flex flex-col gap-4">
          <Text variant="body" tone="secondary">
            Here is exactly what happens when you fire {name}.
          </Text>
          <ul className="flex flex-col gap-2.5">
            <FireLine>
              {count > 1
                ? `${name} stops working for all ${count} members of ${teamName}.`
                : `${name} stops working for everyone in ${teamName}.`}
            </FireLine>
            <FireLine>Installed workflows stay with {teamName}.</FireLine>
            {isError ? (
              <FireLine>
                Couldn&apos;t load {name}&apos;s routines. Those that are on
                stop too.{" "}
                <Button
                  variant="link"
                  size="inline-xs"
                  onClick={() => void refetch()}
                >
                  Try again
                </Button>
              </FireLine>
            ) : routineCount ? (
              <FireLine>
                {routineCount === 1
                  ? `${name}'s routine stops.`
                  : `${name}'s ${routineCount} routines stop.`}
              </FireLine>
            ) : null}
            <FireLine>
              {name}&apos;s work stays {teamName}&apos;s.
            </FireLine>
          </ul>
          <FireExpertFooter
            expertName={name}
            isFiring={actions.isFiring}
            // Not while a pause is on its way: its end reads the expert again,
            // which would be gone by then.
            isPreviewLoading={isLoading || actions.isChanging}
            onClose={actions.closeFire}
            onFire={actions.fire}
          />
        </div>
      </Dialog.Content>
    </Dialog>
  );
}
