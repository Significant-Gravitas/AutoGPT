import { Button } from "@/components/atoms/Button/Button";
import type { ButtonProps } from "@/components/atoms/Button/helpers";
import { ReadOnlyReasonTooltip } from "@/components/atoms/Tooltip/ReadOnlyReasonTooltip";

type Props = Extract<ButtonProps, { as?: "button" }> & {
  // Why the server would refuse it (`useOrgWork`, or `useChatWork` for a chat);
  // null while it wouldn't.
  offReason: string | null;
};

// A button that starts something new: off, with the reason, once the
// organization's plan has stopped.
export function WorkButton({ offReason, disabled, ...button }: Props) {
  return (
    <ReadOnlyReasonTooltip reason={offReason}>
      <Button {...button} disabled={disabled || offReason !== null} />
    </ReadOnlyReasonTooltip>
  );
}
