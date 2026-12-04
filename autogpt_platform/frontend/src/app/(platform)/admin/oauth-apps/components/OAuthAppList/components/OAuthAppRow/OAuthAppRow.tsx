"use client";

import { format } from "date-fns";

import type { AdminOAuthApp } from "@/app/api/__generated__/models/adminOAuthApp";
import { Badge } from "@/components/atoms/Badge/Badge";
import { Button } from "@/components/atoms/Button/Button";
import { Text } from "@/components/atoms/Text/Text";

import { TurnOffOAuthAppDialog } from "../../../TurnOffOAuthAppDialog/TurnOffOAuthAppDialog";
import { ownerlessOwner } from "./helpers";
import { useOAuthAppRow } from "./useOAuthAppRow";

interface Props {
  app: AdminOAuthApp;
  onEdit: (app: AdminOAuthApp) => void;
  onDelete: (app: AdminOAuthApp) => void;
}

export function OAuthAppRow({ app, onEdit, onDelete }: Props) {
  const {
    toggleActive,
    confirmTurnOff,
    cancelTurnOff,
    isConfirmingTurnOff,
    isToggling,
    turningOn,
  } = useOAuthAppRow(app);

  return (
    <li
      aria-label={app.name}
      className="flex flex-col gap-3 rounded-xl border border-border-base bg-surface p-4 shadow-sm md:flex-row md:items-start md:justify-between"
    >
      <AppDetails app={app} />
      <div className="flex shrink-0 flex-wrap gap-2">
        <Button
          variant="secondary"
          size="small"
          aria-label={`Edit ${app.name}`}
          onClick={() => onEdit(app)}
        >
          Edit
        </Button>
        <Button
          variant="secondary"
          size="small"
          aria-label={`${turningOn ? "Turn on" : "Turn off"} ${app.name}`}
          loading={isToggling && !isConfirmingTurnOff}
          onClick={toggleActive}
        >
          {turningOn ? "Turn on" : "Turn off"}
        </Button>
        <Button
          variant="destructive"
          size="small"
          aria-label={`Delete ${app.name}`}
          onClick={() => onDelete(app)}
        >
          Delete
        </Button>
      </div>
      {isConfirmingTurnOff ? (
        <TurnOffOAuthAppDialog
          app={app}
          isPending={isToggling}
          onConfirm={confirmTurnOff}
          onClose={cancelTurnOff}
        />
      ) : null}
    </li>
  );
}

function AppDetails({ app }: { app: AdminOAuthApp }) {
  return (
    <div className="flex min-w-0 flex-col gap-1.5">
      <div className="flex flex-wrap items-center gap-2">
        <Text variant="large" weight="medium" className="break-words">
          {app.name}
        </Text>
        <Badge variant="info" size="small">
          {app.is_public ? "Public" : "Confidential"}
        </Badge>
        <Badge variant={app.is_active ? "success" : "warning"} size="small">
          {app.is_active ? "On" : "Off"}
        </Badge>
      </div>
      <Text variant="small" mono tone="emphasis" className="break-all">
        {app.client_id}
      </Text>
      <Text variant="small" tone="secondary">
        Owner: {app.owner_email ?? ownerlessOwner(app.client_id)} · Registered{" "}
        {format(app.created_at, "d MMM yyyy")}
      </Text>
      <ul aria-label="Scopes" className="flex flex-wrap gap-1">
        {app.scopes.map((scope) => (
          <li key={scope}>
            <Badge variant="outline" size="tiny-normal">
              <span className="font-mono">{scope}</span>
            </Badge>
          </li>
        ))}
      </ul>
    </div>
  );
}
