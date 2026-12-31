import { ArrowRight01Icon } from "@hugeicons/core-free-icons";
import { useRef } from "react";
import {
  Pressable,
  ScrollView,
  Text,
  useWindowDimensions,
  View,
  type ScrollViewInstance,
} from "react-native";
import { useKeyboardState } from "react-native-keyboard-controller";

import { Button } from "@/components/Button";
import { Icon } from "@/components/Icon";
import { createStyles, spacing, type, useColors } from "@/lib/theme";

import {
  approveLabel,
  headlineText,
  previewText,
  reasonLine,
  rejectLabel,
  type ApprovalItem,
  type CardStatus,
} from "../helpers";
import { IrreversibleBadge } from "./IrreversibleBadge";

// How much of the window the request can take. A small phone with its keyboard open has no
// more for it than the second.
const SHARE_OF_THE_WINDOW = 0.45;
const SHARE_WITH_THE_KEYBOARD = 0.25;

interface Props {
  item: ApprovalItem;
  status: CardStatus;
  failed: boolean;
  onOpen: () => void;
  onApprove: () => void;
  onReject: () => void;
}

/** One held call: what it does and a short look at its inputs; tap for the rest. */
export function PendingCard({ item, status, failed, onOpen, onApprove, onReject }: Props) {
  const styles = useStyles();
  const colors = useColors();
  const { height } = useWindowDimensions();
  const isTyping = useKeyboardState((state) => state.isVisible);
  const share = isTyping ? SHARE_WITH_THE_KEYBOARD : SHARE_OF_THE_WINDOW;
  const request = useRef<ScrollViewInstance>(null);
  const busy = status !== "idle";
  const reason = reasonLine(item);
  const words = item.plainWords;
  const preview = previewText(item);

  // An iPhone shows a scroll bar only while something moves, so nothing would tell that the
  // request goes on.
  function showThatItScrolls() {
    request.current?.flashScrollIndicators();
  }

  return (
    <View style={styles.card}>
      <ScrollView
        ref={request}
        testID="held-request"
        onLayout={showThatItScrolls}
        bounces={false}
        persistentScrollbar
        keyboardShouldPersistTaps="handled"
        style={{ maxHeight: height * share }}
      >
        <Pressable
          accessibilityRole="button"
          accessibilityHint="Shows the full request"
          onPress={onOpen}
          style={({ pressed }) => [styles.summary, pressed && styles.pressed]}
        >
          <View style={styles.text}>
            <Text style={styles.headline} numberOfLines={2}>
              {item.headline.ask}
              {item.headline.object ? (
                <Text style={styles.object}>{` ${item.headline.object}`}</Text>
              ) : null}
            </Text>
            {item.subject.irreversible ? <IrreversibleBadge /> : null}
            {reason ? <Text style={styles.reason}>{reason}</Text> : null}
            {item.details.map((line, index) => (
              <Text key={index} style={styles.reason}>
                {line}
              </Text>
            ))}
            {preview ? (
              <Text style={styles.preview} numberOfLines={2}>
                {preview}
              </Text>
            ) : null}
            {words ? (
              <View style={styles.words}>
                <Text style={styles.preview}>What it does (automatic summary, can be wrong)</Text>
                <Text style={styles.title}>{words.title}</Text>
                <Text style={styles.reason}>{words.undo}</Text>
              </View>
            ) : null}
          </View>
          <Icon icon={ArrowRight01Icon} size={18} color={colors.textTertiary} />
        </Pressable>
      </ScrollView>
      {failed ? (
        <Text accessibilityLiveRegion="polite" style={styles.error}>
          {"Couldn't confirm your answer. Check the chat before trying again."}
        </Text>
      ) : null}
      <View style={styles.actions}>
        <Button
          label={status === "approving" ? "Approving…" : approveLabel(item)}
          accessibilityLabel={`${approveLabel(item)}: ${headlineText(item)}`}
          onPress={onApprove}
          size="small"
          isLoading={status === "approving"}
          disabled={busy}
        />
        <Button
          label={status === "rejecting" ? "Rejecting…" : rejectLabel(item)}
          accessibilityLabel={`${rejectLabel(item)}: ${headlineText(item)}`}
          onPress={onReject}
          variant="secondary"
          size="small"
          isLoading={status === "rejecting"}
          disabled={busy}
        />
      </View>
    </View>
  );
}

const useStyles = createStyles((colors) => ({
  card: { gap: spacing.sm, paddingBottom: spacing.md },
  summary: {
    flexDirection: "row",
    alignItems: "center",
    gap: spacing.sm,
    paddingHorizontal: spacing.md,
    paddingVertical: spacing.sm,
  },
  pressed: { backgroundColor: colors.surfacePressed },
  text: { flex: 1, minWidth: 0, gap: 4, alignItems: "flex-start" },
  headline: { ...type.body, color: colors.text },
  object: { fontWeight: "600" },
  reason: { ...type.small, color: colors.textSecondary },
  preview: { ...type.small, color: colors.textTertiary },
  words: { gap: 2, marginTop: spacing.xs },
  title: { ...type.label, color: colors.text },
  error: { ...type.small, color: colors.error, paddingHorizontal: spacing.md },
  actions: { flexDirection: "row", flexWrap: "wrap", gap: spacing.sm, paddingHorizontal: spacing.md },
}));
