import { Text } from "react-native";

import { Button } from "@/components/Button";
import { BottomSheet } from "@/features/connections/components/BottomSheet";
import { SheetField } from "@/features/connections/components/CredentialSheet/components/SheetField";
import { createStyles, type } from "@/lib/theme";

import type { SharedContent } from "../../helpers";
import { RecipientChips } from "./components/RecipientChips";
import { SharedPreview } from "./components/SharedPreview";
import { useIncomingShareSheet, type SendResult } from "./useIncomingShareSheet";

interface Props {
  content: SharedContent;
  onSend: (send: () => Promise<SendResult>) => void;
  onDone: () => void;
  previousSendInterrupted: boolean;
}

/** A link, text, photo or file shared from another app: who it goes to, a note, Send. */
export function IncomingShareSheet({ content, onSend, onDone, previousSendInterrupted }: Props) {
  const styles = useStyles();
  const share = useIncomingShareSheet(content, onDone);

  function handleSend() {
    onSend(share.send);
  }

  return (
    <BottomSheet isOpen onClose={share.close}>
      <Text accessibilityRole="header" style={styles.heading}>
        Send to
      </Text>
      {previousSendInterrupted ? (
        <Text accessibilityLiveRegion="polite" style={styles.message}>
          {"The previous share didn't send. Share it again to retry."}
        </Text>
      ) : null}
      <RecipientChips
        experts={share.experts}
        selectedID={share.recipientID}
        onSelect={share.selectRecipient}
      />
      <SharedPreview text={share.text} attachments={share.attachments} />
      <SheetField
        label="Note"
        value={share.note}
        onChangeText={share.setNote}
        placeholder="Add a note (optional)"
        autoCapitalize="sentences"
        isMultiline
      />
      {share.message ? (
        <Text accessibilityLiveRegion="polite" style={styles.message}>
          {share.message}
        </Text>
      ) : null}
      <Button
        label="Send"
        onPress={handleSend}
        isLoading={share.isSending}
        disabled={!share.canSend}
        fullWidth
      />
      {share.canOpenInApp ? (
        <Button
          label="Open in AutoGPT"
          variant="secondary"
          onPress={share.openInApp}
          fullWidth
        />
      ) : null}
    </BottomSheet>
  );
}

const useStyles = createStyles((colors) => ({
  heading: { ...type.headline, color: colors.text },
  message: { ...type.small, color: colors.error },
}));
