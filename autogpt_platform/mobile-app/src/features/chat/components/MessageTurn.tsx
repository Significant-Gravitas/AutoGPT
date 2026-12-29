import type { ChatStatus } from "ai";
import { Pressable, View, type LayoutChangeEvent } from "react-native";
import Animated, { FadeIn, FadeInDown } from "react-native-reanimated";

import type { ToastState } from "@/components/useToast";
import { createStyles, spacing } from "@/lib/theme";

import { openMessageActions } from "../messageActions";
import { isLocalMessage, messageText } from "../messageText";
import { messageNotice } from "../notice";
import { groupParts, splitLiveTail } from "../steps";
import type { Turn } from "../turns";
import { MessageBubble } from "./MessageBubble";
import { ThinkingIndicator } from "./ThinkingIndicator";

interface Props {
  turn: Turn;
  sessionID: string;
  expertID: string | null;
  isLast: boolean;
  status: ChatStatus;
  onSend: (text: string) => boolean;
  onToast: (toast: ToastState) => void;
  /** Opens a message's words to select a part to quote. */
  onSelectText?: (text: string) => void;
  onLayout?: (event: LayoutChangeEvent) => void;
}

export function MessageTurn({
  turn,
  sessionID,
  expertID,
  isLast,
  status,
  onSend,
  onToast,
  onSelectText,
  onLayout,
}: Props) {
  const styles = useStyles();
  const isBusy = status === "submitted" || status === "streaming";
  const finalItem = turn.items[turn.items.length - 1];
  const liveTail =
    isLast && isBusy
      ? finalItem?.message.role === "assistant"
        ? splitLiveTail(groupParts(finalItem.message.parts), true)
        : { visibleBlocks: [], isThinking: true, activeKind: null }
      : null;

  return (
    <View onLayout={onLayout} style={styles.turn}>
      {turn.items.map(({ message, replyText }, index) => {
        const isFinal = isLast && index === turn.items.length - 1;
        const itemIsLive = isBusy && isFinal && message.role === "assistant";
        if (message.role === "assistant" && !messageNotice(message.metadata)) {
          const { visibleBlocks } = itemIsLive && liveTail
            ? liveTail
            : splitLiveTail(groupParts(message.parts), itemIsLive);
          if (visibleBlocks.length === 0) return null;
        }
        // Only what was sent or streamed just now fades in, never history.
        const isFresh = isLast && isBusy && isLocalMessage(message, sessionID);
        const entering = !isFresh
          ? undefined
          : message.role === "user"
            ? FadeInDown.duration(220)
            : FadeIn.duration(220);

        function handleLongPress() {
          void openMessageActions(messageText(message), onSelectText);
        }

        return (
          <Animated.View key={message.id} entering={entering}>
            <Pressable delayLongPress={350} onLongPress={handleLongPress}>
              <MessageBubble
                message={message}
                sessionID={sessionID}
                expertID={expertID}
                isLive={itemIsLive}
                replyText={replyText}
                isBusy={isBusy}
                onSend={onSend}
                onToast={onToast}
              />
            </Pressable>
          </Animated.View>
        );
      })}
      {liveTail?.isThinking ? (
        <ThinkingIndicator key={turn.key} activeKind={liveTail.activeKind} />
      ) : null}
    </View>
  );
}

const useStyles = createStyles(() => ({
  turn: { gap: spacing.lg, paddingTop: spacing.lg },
}));
