import { Cancel01Icon } from "@hugeicons/core-free-icons";
import {
  ScrollView,
  StyleSheet,
  Text,
  TextInput,
  View,
} from "react-native";
import { KeyboardAvoidingView } from "react-native-keyboard-controller";

import { ExpertAvatar } from "@/components/ExpertAvatar";
import { IconButton } from "@/components/IconButton";
import { ScreenHeader } from "@/components/ScreenHeader";
import { AreaPicker } from "@/features/createExpert/components/AreaPicker";
import { CreateExpertFooter } from "@/features/createExpert/components/CreateExpertFooter";
import { StarterSkills } from "@/features/createExpert/components/StarterSkills";
import { NAME_MAX_LENGTH } from "@/features/createExpert/helpers";
import { useCreateExpert } from "@/features/createExpert/useCreateExpert";
import { createStyles, radius, spacing, type, useColors } from "@/lib/theme";

const PREVIEW_SIZE = 84;

export default function CreateExpertScreen() {
  const form = useCreateExpert();
  const styles = useStyles();
  const colors = useColors();

  function handleCreate() {
    void form.create();
  }

  return (
    <KeyboardAvoidingView
      behavior="padding"
      style={styles.screen}
    >
      <ScreenHeader
        title="Create an expert"
        left={<IconButton icon={Cancel01Icon} label="Close" onPress={form.close} />}
      />
      <ScrollView
        style={styles.scroll}
        contentContainerStyle={styles.content}
        keyboardShouldPersistTaps="handled"
      >
        <View style={styles.preview}>
          <ExpertAvatar
            name={form.name || "Your expert"}
            source={form.previewSource}
            size={PREVIEW_SIZE}
            tint={form.previewTint}
          />
        </View>
        <View style={styles.fields}>
          <TextInput
            accessibilityLabel="Name"
            placeholder="Name your expert"
            placeholderTextColor={colors.textTertiary}
            selectionColor={colors.brand}
            value={form.name}
            onChangeText={form.setName}
            maxLength={NAME_MAX_LENGTH}
            autoCapitalize="words"
            autoCorrect={false}
            editable={!form.isCreating}
            style={styles.input}
          />
          <Text style={styles.hint}>
            Name them after the job, like Invoice Chaser. They work out what to do from the name
            and the area.
          </Text>
        </View>
        <AreaPicker selected={form.family} onSelect={form.setFamily} />
        <StarterSkills skills={form.skills} />
      </ScrollView>
      <CreateExpertFooter
        error={form.error}
        canCreate={form.canCreate}
        isCreating={form.isCreating}
        onCancel={form.close}
        onCreate={handleCreate}
      />
    </KeyboardAvoidingView>
  );
}

const useStyles = createStyles((colors) => ({
  screen: { flex: 1, backgroundColor: colors.background },
  scroll: { flex: 1 },
  content: {
    gap: spacing.xl,
    paddingHorizontal: spacing.lg,
    paddingTop: spacing.md,
    paddingBottom: spacing.xl,
  },
  preview: {
    alignSelf: "center",
    padding: 2,
    borderRadius: PREVIEW_SIZE,
    borderWidth: 2,
    borderColor: colors.brand,
  },
  fields: { gap: spacing.sm },
  hint: { ...type.small, color: colors.textSecondary },
  input: {
    ...type.body,
    paddingHorizontal: spacing.lg,
    paddingVertical: spacing.md,
    borderRadius: radius.md,
    borderWidth: StyleSheet.hairlineWidth,
    borderColor: colors.border,
    backgroundColor: colors.surface,
    color: colors.text,
  },
}));
