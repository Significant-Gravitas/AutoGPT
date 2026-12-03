import type { ChatParticipantsResponse } from "@/app/api/__generated__/models/chatParticipantsResponse";
import { Button } from "@/components/atoms/Button/Button";
import { Text } from "@/components/atoms/Text/Text";
import type { UIMessage } from "ai";
import type { ChatScope } from "../../../useChatParticipants";
import { getStartOptions } from "../../helpers";
import { CandidateList } from "./components/CandidateList";
import { HistoryChoice } from "./components/HistoryChoice";
import { useAddPeople } from "./useAddPeople";

interface Props {
  scope: ChatScope;
  people: ChatParticipantsResponse;
  currentUserId: string | null;
  isCopyFlow: boolean;
  messages: UIMessage[];
}

export function AddPeople({
  scope,
  people,
  currentUserId,
  isCopyFlow,
  messages,
}: Props) {
  const state = useAddPeople({ scope, people, currentUserId, isCopyFlow });

  return (
    <section
      aria-label="Add people"
      className="flex flex-col gap-3 border-t border-separator pt-4"
    >
      <Text variant="body" weight="medium">
        Add people from your organization
      </Text>
      {isCopyFlow && (
        <Text variant="small" tone="secondary">
          This chat already has messages, so the people you add get a new chat
          with you, with as much of this one as you choose. This chat stays
          private.
        </Text>
      )}
      <CandidateList
        candidates={state.candidates}
        isLoading={state.isLoadingMembers}
        error={state.membersError}
        selected={state.selected}
        onToggle={state.toggle}
      />
      {isCopyFlow && (
        <HistoryChoice
          history={state.copy.history}
          onHistoryChange={state.copy.setHistory}
          startOptions={getStartOptions(messages)}
          fromSequence={state.copy.fromSequence}
          onFromSequenceChange={state.copy.setFromSequence}
          preview={state.copy.preview}
          isLoadingPreview={state.copy.isLoadingPreview}
        />
      )}
      <div className="flex justify-end">
        <Button
          size="small"
          onClick={state.submit}
          disabled={!state.canSubmit}
          loading={state.isSubmitting}
        >
          {isCopyFlow ? "Share as a new chat" : "Add to chat"}
        </Button>
      </div>
    </section>
  );
}
