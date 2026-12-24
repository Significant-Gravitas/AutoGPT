"use client";

import { PlusSignIcon } from "@hugeicons/core-free-icons";

import { Button } from "@/components/atoms/Button/Button";
import { Text } from "@/components/atoms/Text/Text";

import { DeleteOAuthAppDialog } from "../DeleteOAuthAppDialog/DeleteOAuthAppDialog";
import { EditOAuthAppDialog } from "../EditOAuthAppDialog/EditOAuthAppDialog";
import { LocalExecutorCard } from "../LocalExecutorCard/LocalExecutorCard";
import { McpSignInCard } from "../McpSignInCard/McpSignInCard";
import { OAuthAppList } from "../OAuthAppList/OAuthAppList";
import { RegisterOAuthAppDialog } from "../RegisterOAuthAppDialog/RegisterOAuthAppDialog";
import { useOAuthAppsView } from "./useOAuthAppsView";

export function OAuthAppsView() {
  const {
    registering,
    openRegister,
    closeRegister,
    editing,
    deleting,
    openEdit,
    openDelete,
    closeEdit,
    closeDelete,
  } = useOAuthAppsView();

  return (
    <div className="mx-auto flex w-full max-w-5xl flex-col gap-6 p-4 sm:p-6">
      <header className="flex flex-col gap-3 sm:flex-row sm:items-end sm:justify-between">
        <div className="flex flex-col gap-1">
          <Text variant="h3" as="h1">
            OAuth Apps
          </Text>
          <Text variant="body" tone="secondary">
            Apps that sign people in with their AutoGPT account. Register one,
            change what it may ask for, or turn it off.
          </Text>
        </div>
        <Button
          variant="primary"
          size="small"
          leadingIcon={PlusSignIcon}
          onClick={() => openRegister()}
        >
          Register app
        </Button>
      </header>

      <LocalExecutorCard />
      <McpSignInCard onRegister={openRegister} />
      <OAuthAppList onEdit={openEdit} onDelete={openDelete} />

      {registering ? (
        <RegisterOAuthAppDialog scopes={registering} onClose={closeRegister} />
      ) : null}
      {editing ? (
        <EditOAuthAppDialog
          key={editing.id}
          app={editing}
          onClose={closeEdit}
        />
      ) : null}
      {deleting ? (
        <DeleteOAuthAppDialog
          key={deleting.id}
          app={deleting}
          onClose={closeDelete}
        />
      ) : null}
    </div>
  );
}
