import { Text, View } from "react-native";

import { Button } from "@/components/Button";
import { BottomSheet } from "@/features/connections/components/BottomSheet";
import type { ChatRule, RuleScope } from "@/lib/api/reviews";
import { createStyles, spacing, type } from "@/lib/theme";

import {
  approveLabel,
  reasonLine,
  rejectLabel,
  ruleOptions,
  type ApprovalItem,
  type CardStatus,
} from "../../helpers";
import { IrreversibleBadge } from "../IrreversibleBadge";
import { RequestDetails } from "./RequestDetails";
import { RuleOptions } from "./RuleOptions";

interface Props {
  item: ApprovalItem | null;
  status: CardStatus;
  failed: boolean;
  /** Who would stop asking: the chat's expert, or Otto. */
  who: string;
  onAnswer: (item: ApprovalItem, approved: boolean, rule?: ChatRule, scope?: RuleScope) => void;
  onClose: () => void;
}

/** The full request behind a card, with every way to answer it. */
export function ApprovalSheet({ item, status, failed, who, onAnswer, onClose }: Props) {
  const styles = useStyles();

  function renderBody(open: ApprovalItem) {
    const busy = status !== "idle";
    const reason = reasonLine(open);
    const rules = ruleOptions(open);
    return (
      <View style={styles.body}>
        <View style={styles.top}>
          <Text accessibilityRole="header" style={styles.heading}>
            {open.headline.ask}
            {open.headline.object ? (
              <Text style={styles.object}>{` ${open.headline.object}`}</Text>
            ) : null}
          </Text>
          {open.subject.irreversible ? <IrreversibleBadge /> : null}
          {reason ? <Text style={styles.reason}>{reason}</Text> : null}
          {open.details.map((line) => (
            <Text key={line} style={styles.reason}>
              {line}
            </Text>
          ))}
        </View>
        <RequestDetails item={open} />
        {failed ? (
          <Text accessibilityLiveRegion="polite" style={styles.error}>
            {"Couldn't confirm your answer. Check the chat before trying again."}
          </Text>
        ) : null}
        <View style={styles.actions}>
          <Button
            label={status === "approving" ? "Approving…" : approveLabel(open)}
            onPress={() => onAnswer(open, true)}
            isLoading={status === "approving"}
            disabled={busy}
            fullWidth
          />
          <Button
            label={status === "rejecting" ? "Rejecting…" : rejectLabel(open)}
            onPress={() => onAnswer(open, false)}
            variant="secondary"
            isLoading={status === "rejecting"}
            disabled={busy}
            fullWidth
          />
        </View>
        {rules.length > 0 ? (
          <RuleOptions
            item={open}
            rules={rules}
            who={who}
            disabled={busy}
            onPick={(rule, scope) => onAnswer(open, true, rule, scope)}
          />
        ) : null}
      </View>
    );
  }

  return (
    <BottomSheet isOpen={item !== null} onClose={onClose}>
      {item ? renderBody(item) : null}
    </BottomSheet>
  );
}

const useStyles = createStyles((colors) => ({
  body: { gap: spacing.lg },
  top: { gap: spacing.sm, alignItems: "flex-start" },
  heading: { ...type.heading, color: colors.text },
  object: { fontWeight: "700" },
  reason: { ...type.small, fontSize: 14, lineHeight: 20, color: colors.textSecondary },
  error: { ...type.small, color: colors.error },
  actions: { gap: spacing.sm },
}));
