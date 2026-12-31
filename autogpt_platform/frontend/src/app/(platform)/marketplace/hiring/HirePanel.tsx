import { Button } from "@/components/atoms/Button/Button";
import { Text } from "@/components/atoms/Text/Text";
import type { Org } from "@/services/org-team/store";
import { describeHire, hireLabel } from "./helpers";
import { HireForField } from "./HireForField";
import type { Hiring } from "./useHiring";

interface Props {
  expertName: string;
  company: Org;
  hiring: Hiring;
  isHiring: boolean;
  /** In a panel or a drawer of its own, the list doesn't fold away. */
  alwaysOpen?: boolean;
  onHire: () => void;
}

/** Who the hire is for, what that means, and the button that says it again. */
export function HirePanel({
  expertName,
  company,
  hiring,
  isHiring,
  alwaysOpen,
  onHire,
}: Props) {
  const { hireFor } = hiring;
  return (
    <div className="flex flex-col gap-3">
      <HireForField
        expertName={expertName}
        company={company}
        hireFor={hireFor}
        alwaysOpen={alwaysOpen}
      />
      <HireLine expertName={expertName} hiring={hiring} />
      <HireButton hiring={hiring} isHiring={isHiring} onHire={onHire} />
    </div>
  );
}

interface LineProps {
  expertName: string;
  hiring: Hiring;
}

/** Who will have the expert, and whose connections it uses. */
export function HireLine({ expertName, hiring }: LineProps) {
  const line = describeHire(expertName, hiring.hireFor.targets);
  return line ? (
    <Text variant="small" tone="secondary">
      {line}
    </Text>
  ) : null;
}

interface ButtonProps {
  hiring: Hiring;
  isHiring: boolean;
  onHire: () => void;
}

export function HireButton({ hiring, isHiring, onHire }: ButtonProps) {
  const { targets, isNobody, isReadOnly, isUndecided } = hiring.hireFor;
  return (
    <Button
      variant="primary"
      size="small"
      className="w-full"
      loading={isHiring || isUndecided}
      disabled={isNobody || isReadOnly}
      onClick={onHire}
    >
      {hireLabel(targets)}
    </Button>
  );
}
