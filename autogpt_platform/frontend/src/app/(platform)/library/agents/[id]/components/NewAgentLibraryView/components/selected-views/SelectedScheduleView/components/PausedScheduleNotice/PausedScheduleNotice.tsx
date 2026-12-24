import { Text } from "@/components/atoms/Text/Text";
import {
  Alert,
  AlertDescription,
  AlertTitle,
} from "@/components/molecules/Alert/Alert";

interface Props {
  reason: string;
}

export function PausedScheduleNotice({ reason }: Props) {
  return (
    <Alert variant="warning" data-testid="paused-schedule-notice">
      <AlertTitle>This schedule is paused</AlertTitle>
      <AlertDescription>
        <Text variant="body">
          {reason} It runs again by itself once the plan is renewed.
        </Text>
      </AlertDescription>
    </Alert>
  );
}
