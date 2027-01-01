import Image from "next/image";
import { Button } from "../atoms/Button/Button";

interface Props {
  onClick: () => void;
  isLoading?: boolean;
  disabled?: boolean;
  /** Shows the provider's name alone, for two buttons side by side. */
  isShort?: boolean;
}

export function MicrosoftOAuthButton({
  onClick,
  isLoading,
  disabled,
  isShort,
}: Props) {
  return (
    <Button
      type="button"
      variant="secondary"
      className="w-full"
      onClick={onClick}
      disabled={disabled}
      loading={isLoading}
      aria-label={isShort ? "Continue with Microsoft" : undefined}
    >
      <Image src="/integrations/microsoft.webp" alt="" width={20} height={20} />
      {isLoading
        ? "Connecting…"
        : isShort
          ? "Microsoft"
          : "Continue with Microsoft"}
    </Button>
  );
}
