import { Tick02Icon } from "@hugeicons/core-free-icons";
import { useState } from "react";
import { Pressable, StyleSheet, Text, View } from "react-native";

import { Icon } from "@/components/Icon";
import type { ChatRule, RuleScope } from "@/lib/api/reviews";
import { createStyles, radius, spacing, type, useColors } from "@/lib/theme";

import { RULE_SCOPES, ruleCopy, scopeLabel, type ApprovalItem } from "../../helpers";

interface Props {
  item: ApprovalItem;
  rules: ChatRule[];
  who: string;
  disabled: boolean;
  onPick: (rule: ChatRule, scope: RuleScope) => void;
}

/** Approve and stop asking: where the rule holds, then which rule. */
export function RuleOptions({ item, rules, who, disabled, onPick }: Props) {
  const [scope, setScope] = useState<RuleScope>("expert");
  const styles = useStyles();
  const colors = useColors();

  return (
    <View style={styles.section}>
      <Text accessibilityRole="header" style={styles.title}>
        Stop asking
      </Text>
      <View accessibilityRole="radiogroup" style={styles.list}>
        {RULE_SCOPES.map((option, index) => {
          const isSelected = option === scope;
          return (
            <Pressable
              key={option}
              accessibilityRole="radio"
              accessibilityState={{ checked: isSelected, disabled }}
              disabled={disabled}
              onPress={() => setScope(option)}
              style={({ pressed }) => [styles.row, index > 0 && styles.divided, pressed && styles.pressed]}
            >
              <Text style={styles.label}>{scopeLabel(option, who)}</Text>
              {isSelected ? <Icon icon={Tick02Icon} size={18} color={colors.text} /> : null}
            </Pressable>
          );
        })}
      </View>
      <View style={styles.list}>
        {rules.map((rule, index) => {
          const copy = ruleCopy(rule, scope, item, who);
          return (
            <Pressable
              key={rule}
              accessibilityRole="button"
              accessibilityState={{ disabled }}
              disabled={disabled}
              onPress={() => onPick(rule, scope)}
              style={({ pressed }) => [
                styles.rule,
                index > 0 && styles.divided,
                pressed && styles.pressed,
                disabled && styles.disabled,
              ]}
            >
              <Text style={styles.label}>{copy.title}</Text>
              <Text style={styles.detail}>{copy.detail}</Text>
            </Pressable>
          );
        })}
      </View>
    </View>
  );
}

const useStyles = createStyles((colors) => ({
  section: { gap: spacing.sm },
  title: { ...type.small, color: colors.textTertiary },
  list: {
    overflow: "hidden",
    borderRadius: radius.md,
    borderWidth: 1,
    borderColor: colors.borderBase,
    backgroundColor: colors.background,
  },
  row: {
    flexDirection: "row",
    alignItems: "center",
    gap: spacing.md,
    minHeight: 48,
    paddingHorizontal: spacing.md,
  },
  rule: { gap: 2, paddingHorizontal: spacing.md, paddingVertical: spacing.md },
  divided: { borderTopWidth: StyleSheet.hairlineWidth, borderTopColor: colors.panelDivider },
  pressed: { backgroundColor: colors.surfacePressed },
  disabled: { opacity: 0.5 },
  label: { ...type.label, flex: 1, color: colors.text },
  detail: { ...type.small, color: colors.textSecondary },
}));
