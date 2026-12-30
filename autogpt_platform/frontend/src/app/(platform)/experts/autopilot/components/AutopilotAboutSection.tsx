import { useExpertWords } from "@/services/experts/experts-label";
import { ProfileEntry } from "../../[expertId]/components/ProfileEntry";

const ENTRIES = [
  {
    label: "Identity",
    value:
      "Otto is the generalist at the head of your team. It talks with you directly, answers questions, and runs your workflows on request.",
  },
  {
    label: "Works with",
    value:
      "Every expert you hire. Otto knows what each one can do and hands work to the right expert, then reports back to you.",
  },
  {
    label: "Boundaries",
    value:
      "Otto checks with you before sending, paying for, posting or deleting anything you didn't clearly ask for, and never edits an expert's Soul for you.",
  },
] as const;

export function AutopilotAboutSection() {
  const words = useExpertWords();

  return (
    <section className="space-y-5">
      <dl className="space-y-4">
        <ProfileEntry label="Bio" value={words.ottoBlurb} />
        {ENTRIES.map((entry) => (
          <ProfileEntry
            key={entry.label}
            label={entry.label}
            value={entry.value}
          />
        ))}
      </dl>
    </section>
  );
}
