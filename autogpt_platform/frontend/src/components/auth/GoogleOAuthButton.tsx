import Image from "next/image";
import { Button } from "../atoms/Button/Button";

interface GoogleOAuthButtonProps {
  onClick: () => void;
  isLoading?: boolean;
  disabled?: boolean;
  /** Shows the provider's name alone, for two buttons side by side. */
  isShort?: boolean;
}

export function GoogleOAuthButton({
  onClick,
  isLoading,
  disabled,
  isShort,
}: GoogleOAuthButtonProps) {
  return (
    <Button
      type="button"
      variant="secondary"
      className="w-full"
      onClick={onClick}
      disabled={disabled}
      loading={isLoading}
      aria-label={isShort ? "Continue with Google" : undefined}
    >
      <Image src="/google-logo.svg" alt="" width={20} height={20} />
      {isLoading ? "Connecting…" : isShort ? "Google" : "Continue with Google"}
    </Button>
  );
}
