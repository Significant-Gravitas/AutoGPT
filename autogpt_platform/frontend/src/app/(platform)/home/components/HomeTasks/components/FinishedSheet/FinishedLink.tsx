import { Button } from "@/components/atoms/Button/Button";
import { finishedLabel } from "../../helpers";

interface Props {
  count: number;
  onOpen: () => void;
}

/** "6 tasks finished this week", one click from the finished list. */
export function FinishedLink({ count, onOpen }: Props) {
  if (count <= 0) return null;
  return (
    <div className="mt-2 flex justify-center">
      <Button variant="ghost" size="small" tone="quiet" onClick={onOpen}>
        {finishedLabel(count)}
      </Button>
    </div>
  );
}
