import { format, isValid, parse } from "date-fns";
import { useState, type FormEvent } from "react";

import { Button } from "@/components/atoms/Button/Button";
import { Input } from "@/components/atoms/Input/Input";
import { Dialog } from "@/components/molecules/Dialog/Dialog";

import type { ChosenDays } from "../../../../../spend-days";

interface Props {
  isOpen: boolean;
  start: ChosenDays;
  onChoose: (days: ChosenDays) => void;
  onClose: () => void;
}

export function ChooseDaysDialog({ isOpen, start, onChoose, onClose }: Props) {
  return (
    <Dialog
      title="Choose dates"
      styling={{ maxWidth: "24rem" }}
      controlled={{
        isOpen,
        set: (open) => {
          if (!open) onClose();
        },
      }}
    >
      <Dialog.Content>
        <DaysForm start={start} onChoose={onChoose} onClose={onClose} />
      </Dialog.Content>
    </Dialog>
  );
}

const FIELD_FORMAT = "yyyy-MM-dd";

function DaysForm({ start, onChoose, onClose }: Omit<Props, "isOpen">) {
  const [from, setFrom] = useState(format(start.from, FIELD_FORMAT));
  const [to, setTo] = useState(format(start.to, FIELD_FORMAT));
  const first = readDay(from);
  const last = readDay(to);
  const isWrongWayRound = first !== null && last !== null && last < first;

  function handleSubmit(event: FormEvent) {
    event.preventDefault();
    if (!first || !last || isWrongWayRound) return;
    onChoose({ from: first, to: last });
    onClose();
  }

  return (
    <form onSubmit={handleSubmit}>
      <div
        className={`grid grid-cols-2 items-start gap-3 pt-2 ${isWrongWayRound ? "pb-8" : ""}`}
      >
        <Input
          id="spend-from"
          type="date"
          label="From"
          value={from}
          onChange={(event) => setFrom(event.target.value)}
          wrapperClassName="!mb-0"
        />
        <Input
          id="spend-to"
          type="date"
          label="To"
          value={to}
          error={
            isWrongWayRound
              ? "Pick a day on or after the first one."
              : undefined
          }
          onChange={(event) => setTo(event.target.value)}
          wrapperClassName="!mb-0"
        />
      </div>
      <Dialog.Footer className="max-sm:flex-col-reverse max-sm:items-stretch">
        <Button
          type="button"
          variant="secondary"
          size="small"
          onClick={onClose}
        >
          Not now
        </Button>
        <Button type="submit" size="small" disabled={!first || !last}>
          Show these days
        </Button>
      </Dialog.Footer>
    </form>
  );
}

function readDay(text: string) {
  const day = parse(text, FIELD_FORMAT, new Date());
  return isValid(day) ? day : null;
}
