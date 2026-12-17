import { LabelPill } from "../LabelPill/LabelPill";

interface Props {
  /** The title of the task the card's decision is for. */
  title: string;
  /** Put on the title, so the card's buttons can be described by it. */
  titleId: string;
}

/** Which task a decision is for: "For" and the task's title, in the calm
 *  grey pill an idea's reason uses. */
export function ForPill({ title, titleId }: Props) {
  return (
    <LabelPill slot="for-task" label="For" textId={titleId}>
      {title}
    </LabelPill>
  );
}
