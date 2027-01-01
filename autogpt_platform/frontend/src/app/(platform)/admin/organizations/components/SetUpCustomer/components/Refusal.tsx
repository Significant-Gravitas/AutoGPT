import { Alert, AlertDescription } from "@/components/molecules/Alert/Alert";

export function Refusal({ children }: { children: string | null }) {
  if (!children) return null;
  return (
    <Alert variant="error">
      <AlertDescription className="break-words">{children}</AlertDescription>
    </Alert>
  );
}
