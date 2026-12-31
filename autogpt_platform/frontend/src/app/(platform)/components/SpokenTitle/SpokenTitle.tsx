import { useEffect, useState } from "react";

const SPEAKS_AFTER_MS = 100;

interface Props {
  title: string;
}

/** Says the title to a screen reader without interrupting what it is saying.
 *  A status is only read out when its text changes, so it starts empty. */
export function SpokenTitle({ title }: Props) {
  const [spoken, setSpoken] = useState("");

  useEffect(() => {
    const timer = setTimeout(() => setSpoken(title), SPEAKS_AFTER_MS);
    return () => clearTimeout(timer);
  }, [title]);

  return (
    <span role="status" className="sr-only">
      {spoken}
    </span>
  );
}
