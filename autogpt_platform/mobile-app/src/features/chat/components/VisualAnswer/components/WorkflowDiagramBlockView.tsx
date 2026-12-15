import { ArrowDown01Icon } from "@hugeicons/core-free-icons";
import { Text, View } from "react-native";

import { Icon } from "@/components/Icon";
import { createStyles, radius, spacing, type, useColors } from "@/lib/theme";

import type { WorkflowDiagramBlock } from "../helpers";
import { STATUS_LABELS } from "../tones";
import { BlockCard } from "./BlockCard";

interface Props {
  block: WorkflowDiagramBlock;
}

/** A workflow's steps in order, top to bottom, with the ones in trouble marked. */
export function WorkflowDiagramBlockView({ block }: Props) {
  const styles = useStyles();
  const colors = useColors();
  const lastIndex = block.steps.length - 1;

  return (
    <BlockCard title={block.title}>
      {block.steps.map((step, index) => {
        const status = step.status ?? "idle";
        const statusLabel = STATUS_LABELS[status];
        return (
          <View key={index}>
            <View
              accessible
              accessibilityLabel={[step.label, step.detail, statusLabel].filter(Boolean).join(", ")}
              style={[
                styles.step,
                status === "warning" && styles.warning,
                status === "error" && styles.error,
              ]}
            >
              <Text style={styles.label}>{step.label}</Text>
              {statusLabel ? (
                <Text style={[styles.status, status === "error" ? styles.errorText : styles.warningText]}>
                  {statusLabel}
                </Text>
              ) : null}
              {step.detail ? (
                <Text style={[styles.detail, status === "error" && styles.errorText]}>
                  {step.detail}
                </Text>
              ) : null}
            </View>
            {index < lastIndex ? (
              <View style={styles.arrow}>
                <Icon icon={ArrowDown01Icon} size={14} color={colors.textTertiary} />
              </View>
            ) : null}
          </View>
        );
      })}
    </BlockCard>
  );
}

const useStyles = createStyles((colors) => ({
  step: {
    paddingHorizontal: spacing.md,
    paddingVertical: spacing.sm + 2,
    borderRadius: radius.sm,
    borderWidth: 1,
    borderColor: colors.borderBase,
    backgroundColor: colors.background,
  },
  warning: { borderColor: colors.warning, backgroundColor: colors.warningSurface },
  error: { borderColor: colors.error, backgroundColor: colors.errorSurface },
  label: { ...type.label, color: colors.text },
  detail: { ...type.small, color: colors.textTertiary, marginTop: 2 },
  status: { ...type.small, fontWeight: "500", marginTop: 2 },
  warningText: { color: colors.warning },
  errorText: { color: colors.error },
  arrow: { alignItems: "center", paddingVertical: spacing.xs },
}));
