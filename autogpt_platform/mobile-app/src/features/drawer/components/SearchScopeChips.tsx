import { Pressable, ScrollView, Text } from "react-native";

import { createStyles, radius, spacing } from "@/lib/theme";

import { SEARCH_SCOPES, type SearchScope } from "../helpers";

interface Props {
  scope: SearchScope;
  onChange: (scope: SearchScope) => void;
}

/** One row of chips under the search field: everything, or one kind of thing. */
export function SearchScopeChips({ scope, onChange }: Props) {
  const styles = useStyles();
  return (
    <ScrollView
      horizontal
      showsHorizontalScrollIndicator={false}
      keyboardShouldPersistTaps="handled"
      contentContainerStyle={styles.row}
      style={styles.scroll}
    >
      {SEARCH_SCOPES.map(({ key, label }) => {
        const isOn = key === scope;
        return (
          <Pressable
            key={key}
            accessibilityRole="button"
            accessibilityLabel={`Search ${label.toLowerCase()}`}
            accessibilityState={{ selected: isOn }}
            onPress={() => onChange(key)}
            style={({ pressed }) => [styles.chip, isOn && styles.on, pressed && !isOn && styles.pressed]}
          >
            <Text style={[styles.label, isOn && styles.labelOn]}>{label}</Text>
          </Pressable>
        );
      })}
    </ScrollView>
  );
}

const useStyles = createStyles((colors) => ({
  scroll: { flexGrow: 0 },
  row: { gap: spacing.sm, paddingHorizontal: spacing.lg, paddingTop: spacing.sm },
  chip: {
    height: 32,
    justifyContent: "center",
    paddingHorizontal: 14,
    borderRadius: radius.pill,
    backgroundColor: colors.menuButton,
  },
  on: { backgroundColor: colors.actionStrong },
  pressed: { backgroundColor: colors.surfacePressed },
  label: { fontSize: 13, lineHeight: 17, fontWeight: "500", color: colors.text },
  labelOn: { color: colors.onActionStrong },
}));
