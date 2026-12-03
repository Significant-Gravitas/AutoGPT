"use client";

import { Dialog } from "@/components/molecules/Dialog/Dialog";
import type { UIMessage } from "ai";
import type { ChatScope } from "../useChatParticipants";
import { AddPeople } from "./components/AddPeople/AddPeople";
import { PeopleList } from "./components/PeopleList";
import { useChatPeopleDialog } from "./useChatPeopleDialog";

interface Props extends ChatScope {
  /** The chat's messages: a private chat that has any is shared as a copy. */
  messages: UIMessage[];
  open: boolean;
  onOpenChange: (open: boolean) => void;
}

export function ChatPeopleDialog({
  sessionId,
  organizationId,
  teamId,
  messages,
  open,
  onOpenChange,
}: Props) {
  const scope = { sessionId, organizationId, teamId };
  const state = useChatPeopleDialog(scope);
  const isCopyFlow =
    !!state.people && !state.people.is_multiplayer && messages.length > 0;

  return (
    <Dialog
      title="People in this chat"
      controlled={{ isOpen: open, set: onOpenChange }}
      styling={{ maxWidth: "32rem" }}
    >
      <Dialog.Content>
        <div className="flex flex-col gap-4">
          <PeopleList
            people={state.people}
            isLoading={state.isLoading}
            loadError={state.loadError}
            currentUserId={state.currentUserId}
            isCreator={state.isCreator}
            removingUserId={state.removingUserId}
            onRemove={state.remove}
          />
          {state.people && (
            <AddPeople
              scope={scope}
              people={state.people}
              currentUserId={state.currentUserId}
              isCopyFlow={isCopyFlow}
              messages={messages}
            />
          )}
        </div>
      </Dialog.Content>
    </Dialog>
  );
}
