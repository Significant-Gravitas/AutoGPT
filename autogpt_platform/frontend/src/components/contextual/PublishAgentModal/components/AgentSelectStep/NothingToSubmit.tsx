import { Button } from "@/components/atoms/Button/Button";
import { Icon } from "@/components/atoms/Icon/Icon";
import { Text } from "@/components/atoms/Text/Text";
import { PlusSignIcon } from "@hugeicons/core-free-icons";

interface Props {
  /** The open organization's name; null in the person's own account. */
  orgName: string | null;
  onOpenBuilder: () => void;
}

/** In place of an empty list. An organization can have workflows all the same:
 *  they are its teams', and only a person's own can be submitted. */
export function NothingToSubmit({ orgName, onOpenBuilder }: Props) {
  return (
    <div className="mt-5 flex min-h-[320px] flex-col items-center justify-center gap-4 rounded-2xl border border-dashed border-border-strong bg-surface-muted px-6 py-8 text-center">
      <div className="flex size-11 items-center justify-center rounded-full bg-surface text-foreground-body shadow-subtle">
        <Icon icon={PlusSignIcon} size={20} />
      </div>
      <Text
        variant="large"
        weight="medium"
        className="max-w-full min-w-0 break-words"
      >
        {orgName === null
          ? "No publishable workflows yet"
          : `Nothing to submit from ${orgName}`}
      </Text>
      <Text
        variant="body"
        tone="secondary"
        className="w-full max-w-[460px] break-words"
      >
        {orgName === null
          ? "Create and save a workflow in the builder. It will appear here when a version is ready to submit."
          : `Only a workflow of your own can be submitted to the Marketplace. The ones made in ${orgName} belong to its teams. To submit one of yours, switch to your personal account.`}
      </Text>
      {orgName === null ? (
        <Button onClick={onOpenBuilder}>Open builder</Button>
      ) : null}
    </div>
  );
}
