import { Copy01Icon, MailSend01Icon } from "@hugeicons/core-free-icons";

import { Button } from "@/components/atoms/Button/Button";
import { Dialog } from "@/components/molecules/Dialog/Dialog";
import { toast } from "@/components/molecules/Toast/use-toast";

import { mailURL, messageText, type Message } from "../message";

interface Props {
  message: Message;
}

export function MessageActions({ message }: Props) {
  async function handleCopy() {
    try {
      await navigator.clipboard.writeText(messageText(message));
      toast({
        title: `Copied. Send it to ${message.to}.`,
        variant: "success",
      });
    } catch {
      toast({
        title: "Couldn't copy the message",
        description: "Please copy it manually.",
        variant: "destructive",
      });
    }
  }

  return (
    <Dialog.Footer>
      <Button
        variant="secondary"
        size="small"
        leadingIcon={Copy01Icon}
        onClick={() => void handleCopy()}
      >
        Copy the message
      </Button>
      <Button
        as="NextLink"
        href={mailURL(message)}
        size="small"
        leadingIcon={MailSend01Icon}
      >
        Open in my mail
      </Button>
    </Dialog.Footer>
  );
}
