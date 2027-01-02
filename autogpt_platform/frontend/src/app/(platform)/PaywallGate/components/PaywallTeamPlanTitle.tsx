import { Text } from "@/components/atoms/Text/Text";

interface Props {
  email: string | undefined;
}

// The line above isn't part of the dialog's name: `PaywallModal` says it again
// in the dialog, for those who hear it.
export function PaywallTeamPlanTitle({ email }: Props) {
  return (
    <span className="flex min-w-0 flex-col gap-1 pr-10">
      {email ? (
        <Text
          variant="small"
          as="span"
          tone="muted"
          className="break-words"
          aria-hidden
        >
          Set up by AutoGPT for {email}
        </Text>
      ) : null}
      <span>Your team plan is ready</span>
    </span>
  );
}
