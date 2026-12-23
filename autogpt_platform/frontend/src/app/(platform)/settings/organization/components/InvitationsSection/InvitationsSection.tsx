"use client";

import { Badge } from "@/components/atoms/Badge/Badge";
import { Button } from "@/components/atoms/Button/Button";
import { Input } from "@/components/atoms/Input/Input";
import { Text } from "@/components/atoms/Text/Text";
import {
  Form,
  FormControl,
  FormField,
  FormItem,
  FormLabel,
  FormMessage,
} from "@/components/molecules/Form/Form";
import { MultiToggle } from "@/components/molecules/MultiToggle/MultiToggle";

import { OrgRoleSelect } from "../OrgRoleSelect/OrgRoleSelect";
import { flagsToRole, roleLabel } from "../OrgRoleSelect/roleAccess";
import { InvitationLinkNotice } from "./components/InvitationLinkNotice/InvitationLinkNotice";
import { assignedTeamLabels, ROLE_INVITATION_HINT } from "./helpers";
import { useInvitationsSection } from "./useInvitationsSection";

const ROLE_HINT_ID = "invite-role-hint";

interface Props {
  orgId: string;
  isAdmin: boolean;
  // Only the owner may invite someone as an admin or billing manager; admins
  // invite plain members.
  isOwner?: boolean;
}

export function InvitationsSection({ orgId, isAdmin, isOwner = false }: Props) {
  const {
    form,
    invitations,
    assignableTeams,
    teamNameById,
    isInviting,
    seatRefusal,
    sent,
    roleNeedsVerifiedAddress,
    revokingId,
    resendingId,
    handleInvite,
    handleRevoke,
    handleResend,
    dismissSent,
  } = useInvitationsSection({ orgId, isAdmin });

  if (!isAdmin) {
    return null;
  }

  return (
    <section
      className="flex flex-col gap-4"
      data-testid="org-invitations-section"
    >
      <Text variant="h4" as="h2">
        Invitations
      </Text>

      <Form
        form={form}
        onSubmit={handleInvite}
        className="flex max-w-xl flex-col gap-3"
      >
        <div className="flex flex-wrap items-start gap-3">
          <FormField
            control={form.control}
            name="email"
            render={({ field }) => (
              <FormItem className="min-w-0 flex-1 basis-full sm:basis-0">
                <FormControl>
                  <Input
                    {...field}
                    id={field.name}
                    label=""
                    hideLabel
                    placeholder="teammate@example.com"
                    textSize="body-lg"
                    wrapperClassName="!mb-0"
                  />
                </FormControl>
                <FormMessage />
              </FormItem>
            )}
          />
          {isOwner ? (
            <FormField
              control={form.control}
              name="role"
              render={({ field }) => (
                <FormItem>
                  <FormControl>
                    <OrgRoleSelect
                      id="invite-role"
                      ariaLabel="Role"
                      ariaDescribedBy={
                        roleNeedsVerifiedAddress ? ROLE_HINT_ID : undefined
                      }
                      value={field.value}
                      onChange={field.onChange}
                      size="medium"
                    />
                  </FormControl>
                </FormItem>
              )}
            />
          ) : null}
          <Button type="submit" loading={isInviting}>
            Invite
          </Button>
        </div>

        {roleNeedsVerifiedAddress ? (
          <Text id={ROLE_HINT_ID} variant="small" tone="muted">
            {ROLE_INVITATION_HINT}
          </Text>
        ) : null}

        {seatRefusal ? (
          <Text variant="small" tone="danger" role="alert">
            {seatRefusal}
          </Text>
        ) : null}

        {assignableTeams.length > 0 ? (
          <FormField
            control={form.control}
            name="teamIds"
            render={({ field }) => (
              <FormItem>
                <FormLabel className="text-caption text-foreground-tertiary">
                  Pre-assign to teams
                </FormLabel>
                <FormControl>
                  <MultiToggle
                    aria-label="Pre-assign to teams"
                    items={assignableTeams.map((team) => ({
                      value: team.id,
                      label: team.name,
                    }))}
                    selectedValues={field.value}
                    onChange={field.onChange}
                  />
                </FormControl>
              </FormItem>
            )}
          />
        ) : null}
      </Form>

      {sent ? (
        <InvitationLinkNotice invitation={sent} onDismiss={dismissSent} />
      ) : null}

      {invitations.length > 0 ? (
        <ul className="flex flex-col divide-y divide-separator">
          {invitations.map((invitation) => {
            const role = flagsToRole(invitation);
            // An invitation that hands out a role is its owner's to manage.
            const canManage = isOwner || role === "member";
            return (
              <li
                key={invitation.id}
                className="flex flex-wrap items-center gap-x-3 gap-y-2 py-3"
                data-testid="org-invitation-row"
              >
                <div className="flex min-w-0 flex-1 basis-56 flex-col gap-1">
                  <span className="truncate text-body font-medium">
                    {invitation.email}
                  </span>
                  {invitation.team_ids.length > 0 ? (
                    <div className="flex flex-wrap items-center gap-1">
                      {assignedTeamLabels(
                        invitation.team_ids,
                        teamNameById,
                      ).map((label) => (
                        <Badge key={label} variant="info">
                          {label}
                        </Badge>
                      ))}
                    </div>
                  ) : null}
                  <span className="truncate text-caption text-foreground-tertiary">
                    Expires{" "}
                    {new Date(invitation.expires_at).toLocaleDateString()}
                  </span>
                </div>
                <div className="ml-auto flex items-center gap-3 empty:hidden">
                  {role !== "member" ? (
                    <Badge variant="info">{roleLabel(role)}</Badge>
                  ) : null}
                  {canManage ? (
                    <>
                      <Button
                        variant="ghost"
                        size="small"
                        loading={resendingId === invitation.id}
                        disabled={revokingId !== null}
                        onClick={() => handleResend(invitation)}
                      >
                        Resend
                      </Button>
                      <Button
                        variant="ghost"
                        size="small"
                        loading={revokingId === invitation.id}
                        disabled={resendingId !== null}
                        onClick={() => handleRevoke(invitation)}
                      >
                        Revoke
                      </Button>
                    </>
                  ) : null}
                </div>
              </li>
            );
          })}
        </ul>
      ) : (
        <Text variant="small" className="text-foreground-tertiary">
          No pending invitations.
        </Text>
      )}
    </section>
  );
}
