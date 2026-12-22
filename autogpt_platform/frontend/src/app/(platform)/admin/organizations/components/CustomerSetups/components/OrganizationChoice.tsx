import type { SetupChoice } from "@/app/api/__generated__/models/setupChoice";
import { Button } from "@/components/atoms/Button/Button";
import { Alert, AlertDescription } from "@/components/molecules/Alert/Alert";
import { describeChoice } from "../helpers";

interface Props {
  choice: SetupChoice;
  isSaving: boolean;
  onUse: (organizationName: string) => void;
  onCreate: () => void;
}

export function OrganizationChoice({
  choice,
  isSaving,
  onUse,
  onCreate,
}: Props) {
  return (
    <Alert variant="warning">
      <AlertDescription>
        <span className="flex flex-col items-start gap-3">
          <span>{describeChoice(choice)}</span>
          <span className="flex flex-wrap gap-2">
            {choice.without_plan.map((name) => (
              <Button
                key={name}
                type="button"
                variant="secondary"
                size="small"
                disabled={isSaving}
                onClick={() => onUse(name)}
              >
                {`Use ${name}`}
              </Button>
            ))}
            {choice.named ? (
              <Button
                type="button"
                variant="secondary"
                size="small"
                disabled={isSaving}
                onClick={onCreate}
              >
                {`Create ${choice.named}`}
              </Button>
            ) : null}
          </span>
        </span>
      </AlertDescription>
    </Alert>
  );
}
