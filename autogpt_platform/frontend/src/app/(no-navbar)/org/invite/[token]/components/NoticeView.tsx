import { Button } from "@/components/atoms/Button/Button";
import { Text } from "@/components/atoms/Text/Text";
import { AuthCard } from "@/components/auth/AuthCard";

interface Props {
  title: string;
  message: string;
  isSignedIn: boolean;
}

export function NoticeView({ title, message, isSignedIn }: Props) {
  return (
    <AuthCard title={title}>
      <div className="flex w-full flex-col items-center gap-6">
        <Text variant="body" tone="muted" className="text-center">
          {message}
        </Text>
        <Button
          as="NextLink"
          href={isSignedIn ? "/home" : "/login"}
          variant="outline"
          className="w-full"
        >
          {isSignedIn ? "Go to AutoGPT" : "Sign in to AutoGPT"}
        </Button>
      </div>
    </AuthCard>
  );
}
