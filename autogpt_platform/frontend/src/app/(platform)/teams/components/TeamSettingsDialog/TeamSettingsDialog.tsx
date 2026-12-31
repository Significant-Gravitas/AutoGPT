"use client";

import type { TeamResponse } from "@/app/api/__generated__/models/teamResponse";
import { Button } from "@/components/atoms/Button/Button";
import { Input } from "@/components/atoms/Input/Input";
import { Select } from "@/components/atoms/Select/Select";
import { Text } from "@/components/atoms/Text/Text";
import { Dialog } from "@/components/molecules/Dialog/Dialog";

import {
  MAX_TEAM_NAME_LENGTH,
  MAX_TEAM_PURPOSE_LENGTH,
  NO_PLACEHOLDER,
  generalPurpose,
  isLongTeamName,
  teamInSentence,
} from "../../helpers";
import { JoinPolicyChoice } from "../JoinPolicyChoice/JoinPolicyChoice";
import { GoingPrivate } from "./components/GoingPrivate";
import { OpeningUp } from "./components/OpeningUp";
import { type ExpertManagers, useTeamSettings } from "./useTeamSettings";

interface Props {
  orgID: string;
  orgName: string;
  team: TeamResponse;
  onClose: () => void;
}

/** A team's name, purpose and access, for whoever may change them. Mounted
 *  while it is open, so it always starts from the team as it is. */
export function TeamSettingsDialog({ orgID, orgName, team, onClose }: Props) {
  const {
    values,
    setName,
    setPurpose,
    setJoinPolicy,
    setExpertManagers,
    nameError,
    canSave,
    isSaving,
    question,
    keepEditing,
    keepJoinPolicy,
    handleSave,
    save,
    close,
    discard,
  } = useTeamSettings({ orgID, team, onClose });
  const teamName = teamInSentence(team.name);
  // The server doesn't tell someone outside a private team what it is for.
  const isPurposeHidden = !team.is_member && team.join_policy !== "OPEN";
  const titles = {
    private: `Make ${teamName} private?`,
    open: `Open ${teamName} to everyone at ${orgName}?`,
    discard: `Discard your changes to ${teamName}?`,
  };

  return (
    <Dialog
      title={
        question
          ? titles[question]
          : isLongTeamName(team.name)
            ? "Team settings"
            : `${team.name} settings`
      }
      styling={{ maxWidth: "30rem" }}
      controlled={{ isOpen: true, set: (open) => (open ? undefined : close()) }}
    >
      <Dialog.Content>
        {question === "private" ? (
          <GoingPrivate
            orgID={orgID}
            team={team}
            onKeepOpen={keepJoinPolicy}
            onConfirm={() => void save()}
          />
        ) : question === "open" ? (
          <OpeningUp
            orgID={orgID}
            team={team}
            onKeepPrivate={keepJoinPolicy}
            onConfirm={() => void save()}
          />
        ) : question === "discard" ? (
          <div className="flex flex-col gap-2 lg:flex-row lg:justify-end lg:gap-3">
            <Button variant="secondary" size="small" onClick={keepEditing}>
              Keep editing
            </Button>
            <Button variant="destructive" size="small" onClick={discard}>
              Discard
            </Button>
          </div>
        ) : (
          <form
            className="flex flex-col gap-4"
            onSubmit={(event) => {
              event.preventDefault();
              if (canSave) handleSave();
            }}
          >
            <Input
              id="team-settings-name"
              label="Name"
              size="small"
              textSize="body-lg"
              value={values.name}
              onChange={(event) => setName(event.target.value)}
              maxLength={MAX_TEAM_NAME_LENGTH}
              disabled={team.is_default}
              hint={team.is_default ? `${team.name} keeps its name.` : null}
              error={nameError ?? undefined}
              wrapperClassName={nameError ? "!mb-5" : "!mb-0"}
            />
            {isPurposeHidden ? (
              <Text variant="small" tone="secondary">
                Only its members see what it&apos;s for.
              </Text>
            ) : (
              <Input
                id="team-settings-purpose"
                label="What is it for?"
                placeholder={
                  team.is_default ? generalPurpose(orgName) : NO_PLACEHOLDER
                }
                size="small"
                textSize="body-lg"
                value={values.purpose}
                onChange={(event) => setPurpose(event.target.value)}
                maxLength={MAX_TEAM_PURPOSE_LENGTH}
                wrapperClassName="!mb-0"
              />
            )}
            {team.is_default ? (
              <Text variant="small" tone="secondary">
                Everyone at {orgName} is in {team.name}. It can&apos;t be made
                private.
              </Text>
            ) : (
              <>
                <JoinPolicyChoice
                  orgName={orgName}
                  value={values.joinPolicy}
                  onChange={setJoinPolicy}
                />
                <Select
                  id="team-settings-expert-managers"
                  label={`Who can manage ${teamName}'s experts`}
                  value={values.expertManagers}
                  onValueChange={(value) =>
                    setExpertManagers(value as ExpertManagers)
                  }
                  options={[
                    { value: "ADMINS", label: "Team admins" },
                    { value: "MEMBERS", label: "Every member" },
                  ]}
                  wrapperClassName="!mb-0"
                />
              </>
            )}
            <Dialog.Footer>
              <Button
                type="submit"
                size="small"
                loading={isSaving}
                disabled={!canSave}
              >
                Save
              </Button>
            </Dialog.Footer>
          </form>
        )}
      </Dialog.Content>
    </Dialog>
  );
}
