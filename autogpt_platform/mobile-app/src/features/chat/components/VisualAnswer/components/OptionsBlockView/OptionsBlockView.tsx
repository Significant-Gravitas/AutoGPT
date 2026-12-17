import { AlertCircleIcon, ArrowRight01Icon, Tick02Icon } from "@hugeicons/core-free-icons";
import { Pressable, Text, View } from "react-native";

import { Icon } from "@/components/Icon";
import { createStyles, radius, spacing, type, useColors } from "@/lib/theme";

import type { OptionsBlock } from "../../helpers";
import { toneSurface, toneText } from "../../tones";
import { useOptionsBlockView } from "./useOptionsBlockView";

interface Props {
  block: OptionsBlock;
  replyText: string | null;
  isBusy: boolean;
  onSend: (text: string) => boolean;
}

/** Next steps to pick with one tap; the pick goes out as the user's reply. */
export function OptionsBlockView({ block, replyText, isBusy, onSend }: Props) {
  const styles = useStyles();
  const colors = useColors();
  const options = useOptionsBlockView({ replyText, isBusy, onSend });

  return (
    <View style={styles.list}>
      {block.items.map((item, index) => {
        const tone = item.tone ?? "neutral";
        const isChosen = options.chosen === item.title;
        const isWarning = tone === "negative" || tone === "warning";
        const icon = isChosen ? Tick02Icon : isWarning ? AlertCircleIcon : ArrowRight01Icon;
        return (
          <Pressable
            key={index}
            accessibilityRole="button"
            accessibilityLabel={item.title}
            accessibilityHint={item.description ?? undefined}
            accessibilityState={{ disabled: options.isDisabled, selected: isChosen }}
            disabled={options.isDisabled}
            onPress={() => options.choose(item.title)}
            style={({ pressed }) => [
              styles.option,
              isChosen && styles.chosen,
              options.isDisabled && !isChosen && styles.settled,
              pressed && styles.pressed,
            ]}
          >
            <View
              style={[
                styles.badge,
                { backgroundColor: tone === "neutral" ? colors.brandSoft : toneSurface(tone, colors) },
              ]}
            >
              <Icon
                icon={icon}
                size={14}
                color={tone === "neutral" ? colors.accentText : toneText(tone, colors)}
              />
            </View>
            <View style={styles.text}>
              <Text style={styles.title}>{item.title}</Text>
              {item.description ? <Text style={styles.description}>{item.description}</Text> : null}
            </View>
          </Pressable>
        );
      })}
    </View>
  );
}

const useStyles = createStyles((colors) => ({
  list: { gap: spacing.sm },
  option: {
    flexDirection: "row",
    alignItems: "flex-start",
    gap: spacing.md,
    padding: spacing.md,
    borderRadius: radius.md,
    borderWidth: 1,
    borderColor: colors.borderBase,
    backgroundColor: colors.surface,
  },
  chosen: { borderColor: colors.borderStrong },
  settled: { opacity: 0.55 },
  pressed: { backgroundColor: colors.surfacePressed },
  badge: {
    width: 28,
    height: 28,
    borderRadius: 14,
    alignItems: "center",
    justifyContent: "center",
  },
  text: { flex: 1, gap: 2 },
  title: { ...type.label, color: colors.text },
  description: { ...type.small, color: colors.textSecondary },
}));
