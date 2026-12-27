import { Text, View } from "react-native";

import { Button } from "@/components/Button";
import type { ToastState } from "@/components/useToast";
import { createStyles, radius, spacing, type } from "@/lib/theme";

import { ApprovalSheet } from "./components/ApprovalSheet/ApprovalSheet";
import { FollowTurn } from "./components/FollowTurn";
import { PendingCard } from "./components/PendingCard";
import { ReceiptLine } from "./components/ReceiptLine";
import { ReceiptLinger } from "./components/ReceiptLinger";
import { useApprovalQueue } from "./useApprovalQueue";

const RECEIPTS_SHOWN = 3;

interface Props {
  sessionID: string;
  isBusy: boolean;
  /** Who the chat is with; null until their name has loaded. */
  recipientName: string | null;
  onTurnFollows: () => void;
  onToast: (toast: ToastState) => void;
}

/** The chat's held calls, oldest first, answered one at a time above the composer. */
export function ApprovalQueue({ sessionID, isBusy, recipientName, onTurnFollows, onToast }: Props) {
  const queue = useApprovalQueue({ sessionID, isBusy, onTurnFollows, onToast });
  const styles = useStyles();
  const current = queue.pending[0];
  if (!current && queue.receipts.length === 0) return null;

  const who = recipientName ?? "This expert";
  const anyBusy = queue.pending.some((item) => queue.statusOf(item.key) !== "idle");

  return (
    <View accessibilityLabel="Waiting for you" style={styles.card}>
      {current ? (
        <>
          <View style={styles.header}>
            <Text accessibilityRole="header" style={styles.title}>
              Waiting for you
            </Text>
            {queue.pending.length > 1 ? (
              <Text style={styles.count}>{`1 of ${queue.pending.length}`}</Text>
            ) : null}
          </View>
          <PendingCard
            key={current.key}
            item={current}
            status={queue.statusOf(current.key)}
            failed={queue.hasFailed(current.key)}
            onOpen={() => queue.open(current.key)}
            onApprove={() => void queue.answer(current, true)}
            onReject={() => void queue.answer(current, false)}
          />
        </>
      ) : null}
      {queue.receipts.length > 0 ? (
        <View accessibilityLiveRegion="polite" style={styles.receipts}>
          {queue.receipts.slice(-RECEIPTS_SHOWN).map((receipt) => (
            <ReceiptLine key={receipt.item.key} receipt={receipt} />
          ))}
        </View>
      ) : null}
      {queue.canContinue ? (
        <View style={styles.footer}>
          <Text style={styles.footerText}>
            Carry on with what you answered. The rest keep waiting.
          </Text>
          <Button
            label="Continue now"
            onPress={() => void queue.continueNow()}
            variant="secondary"
            size="small"
            isLoading={queue.isContinuing}
            disabled={anyBusy}
          />
        </View>
      ) : null}
      {queue.isSettled ? <ReceiptLinger onDone={queue.clearReceipts} /> : null}
      {queue.elsewhereFollowKey ? (
        <FollowTurn key={queue.elsewhereFollowKey} onFollow={onTurnFollows} />
      ) : null}
      <ApprovalSheet
        item={queue.openItem}
        status={queue.openItem ? queue.statusOf(queue.openItem.key) : "idle"}
        failed={queue.openItem ? queue.hasFailed(queue.openItem.key) : false}
        who={who}
        onAnswer={(item, approved, rule, scope) => void queue.answer(item, approved, rule, scope)}
        onClose={queue.close}
      />
    </View>
  );
}

const useStyles = createStyles((colors) => ({
  card: {
    overflow: "hidden",
    marginHorizontal: spacing.lg,
    marginTop: spacing.sm,
    borderRadius: radius.md,
    borderWidth: 1,
    borderColor: colors.borderBase,
    backgroundColor: colors.surface,
  },
  header: {
    flexDirection: "row",
    alignItems: "baseline",
    justifyContent: "space-between",
    gap: spacing.sm,
    paddingHorizontal: spacing.md,
    paddingTop: spacing.md,
  },
  title: { ...type.label, color: colors.text },
  count: { ...type.small, color: colors.textTertiary },
  receipts: { borderTopWidth: 1, borderTopColor: colors.border },
  footer: {
    gap: spacing.sm,
    paddingHorizontal: spacing.md,
    paddingVertical: spacing.sm + 2,
    borderTopWidth: 1,
    borderTopColor: colors.border,
  },
  footerText: { ...type.small, color: colors.textTertiary },
}));
