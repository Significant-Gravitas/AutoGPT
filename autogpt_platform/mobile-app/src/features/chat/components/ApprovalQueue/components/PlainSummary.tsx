import { Text, View } from "react-native";

import { createStyles, radius, spacing, type } from "@/lib/theme";

import type { PlainWords } from "../helpers";

interface Props {
  words: PlainWords;
  /** What the card calls the text it folds below: the command, or the code. */
  codeName: string;
}

/** What the code a call runs does, for a person who can't read it. */
export function PlainSummary({ words, codeName }: Props) {
  const styles = useStyles();
  return (
    <View style={styles.box}>
      <Text style={styles.caption}>What it does</Text>
      <Text style={styles.title}>{words.title}</Text>
      <Text style={styles.line}>{words.does}</Text>
      <Text style={styles.line}>{words.undo}</Text>
      <Text style={styles.caption}>
        {`Automatic summary. It can be wrong; the exact ${codeName} is below.`}
      </Text>
    </View>
  );
}

const useStyles = createStyles((colors) => ({
  box: {
    gap: spacing.xs,
    padding: spacing.md,
    borderRadius: radius.md,
    backgroundColor: colors.background,
  },
  caption: { ...type.small, color: colors.textTertiary },
  title: { ...type.label, color: colors.text },
  line: { ...type.body, fontSize: 15, lineHeight: 21, color: colors.textSecondary },
}));
