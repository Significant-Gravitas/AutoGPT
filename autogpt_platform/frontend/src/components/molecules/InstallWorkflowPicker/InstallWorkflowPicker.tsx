"use client";

import {
  Avatar,
  AvatarFallback,
  AvatarImage,
} from "@/components/atoms/Avatar/Avatar";
import { Button } from "@/components/atoms/Button/Button";
import { Text } from "@/components/atoms/Text/Text";
import { Dialog } from "@/components/molecules/Dialog/Dialog";
import { PickWorkflow } from "./components/PickWorkflow";
import { INSTALL_WORKFLOW_SOURCES } from "./helpers";
import { useInstallWorkflowPicker } from "./useInstallWorkflowPicker";
import { resolveExpertAvatarUrl } from "@/components/molecules/ExpertAvatar/helpers";

interface Props {
  mode: "pick-expert" | "pick-workflow";
  storeListingVersionId?: string;
  expertId?: string;
  open: boolean;
  onClose: () => void;
}

export function InstallWorkflowPicker({
  mode,
  storeListingVersionId,
  expertId,
  open,
  onClose,
}: Props) {
  const { title, hiredExperts, search, options, pendingKey, installOnExpert } =
    useInstallWorkflowPicker({
      mode,
      storeListingVersionId,
      expertId,
      open,
      onClose,
    });

  return (
    <Dialog
      title={title}
      variant="compact"
      styling={{ width: "480px", maxHeight: "70vh" }}
      controlled={{
        isOpen: open,
        set: (nextOpen) => {
          if (!nextOpen) onClose();
        },
      }}
    >
      <Dialog.Content>
        {mode === "pick-expert" ? (
          hiredExperts.length === 0 ? (
            <Text
              variant="body"
              data-slot="install-workflow-picker-empty"
              tone="muted"
            >
              No hired experts yet.
            </Text>
          ) : (
            <div
              data-slot="install-workflow-picker-list"
              className="divide-y divide-separator overflow-hidden rounded-lg border border-border-base/80"
            >
              {hiredExperts.map((expert) => (
                <div
                  key={expert.id}
                  data-slot="install-workflow-picker-option"
                  className="flex items-center gap-3 px-3.5 py-2.5 transition-colors hover:bg-surface-muted"
                >
                  <Avatar
                    data-slot="install-workflow-picker-option-avatar"
                    className="h-9 w-9"
                  >
                    {expert.avatar_url ? (
                      <AvatarImage
                        data-slot="install-workflow-picker-option-avatar-image"
                        src={resolveExpertAvatarUrl(expert.avatar_url)}
                        alt={expert.name}
                      />
                    ) : null}
                    <AvatarFallback data-slot="install-workflow-picker-option-avatar-fallback">
                      {expert.name}
                    </AvatarFallback>
                  </Avatar>
                  <div
                    data-slot="install-workflow-picker-option-text"
                    className="min-w-0 flex-1"
                  >
                    <Text
                      variant="body"
                      weight="medium"
                      data-slot="install-workflow-picker-option-title"
                      className="truncate"
                    >
                      {expert.name}
                    </Text>
                    <Text
                      variant="small"
                      data-slot="install-workflow-picker-option-subtitle"
                      tone="muted"
                    >
                      {expert.role}
                    </Text>
                  </div>
                  <Button
                    variant="secondary"
                    size="small"
                    data-slot="install-workflow-picker-option-install"
                    loading={pendingKey === expert.id}
                    onClick={() => installOnExpert(expert)}
                  >
                    Install
                  </Button>
                </div>
              ))}
            </div>
          )
        ) : (
          <PickWorkflow
            search={search}
            sources={INSTALL_WORKFLOW_SOURCES}
            placeholder={
              search.source === "library"
                ? "Search your workflows"
                : "Search the marketplace"
            }
            options={options}
            emptyLine={
              search.source === "library"
                ? "No workflows in your library."
                : "No workflows found."
            }
            pendingKey={pendingKey}
          />
        )}
      </Dialog.Content>
    </Dialog>
  );
}
