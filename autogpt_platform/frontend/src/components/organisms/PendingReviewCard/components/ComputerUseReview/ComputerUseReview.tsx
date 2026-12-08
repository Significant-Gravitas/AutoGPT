import { Text } from "@/components/atoms/Text/Text";
import { ReviewInputFields } from "../ReviewInputFields/ReviewInputFields";
import { reviewFields } from "../ReviewInputFields/helpers";
import { callFields, type ComputerUseCall } from "./helpers";

interface Props {
  call: ComputerUseCall;
}

/** A computer-use call as its review card shows it: why it asks, and the
 *  call itself in plain fields. Nothing in it can be edited. */
export function ComputerUseReview({ call }: Props) {
  const fields = callFields(call);
  return (
    <div data-slot="computer-use-review" className="space-y-3">
      {call.reason && (
        <Text variant="body" tone="secondary">
          {call.reason}
        </Text>
      )}
      {call.cannotBeUndone && (
        <Text variant="small" weight="medium" tone="warning">
          Can&apos;t be undone
        </Text>
      )}
      <ReviewInputFields
        fields={reviewFields(fields)}
        values={fields}
        onChange={() => undefined}
        readOnly
      />
    </div>
  );
}
