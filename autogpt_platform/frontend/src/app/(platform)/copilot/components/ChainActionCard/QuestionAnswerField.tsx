"use client";

import { Icon } from "@/components/atoms/Icon/Icon";
import { PencilEdit02Icon } from "@hugeicons/core-free-icons";
import { useRef, useState } from "react";
import type { ClarifyingQuestion } from "../../helpers/clarifying-questions";
import { QuestionOptionList } from "./QuestionOptionList";
import { isKey } from "@/lib/keyboard";
import { Button } from "@/components/atoms/Button/Button";

interface Props {
  question: ClarifyingQuestion;
  value: string;
  labelId: string;
  autoFocus: boolean;
  onChange: (value: string) => void;
  onSubmit: () => void;
}

/** The answer input for one question: options render as tappable rows with a
 *  trailing "Type something…" escape hatch into free text; questions without
 *  options go straight to the textarea, with a "Use example" button that
 *  copies the example in while the answer is empty. The options stay on
 *  screen while the user types, and each one can be copied into the textarea
 *  to reword it or merge it with others.
 *  Mounted per-question — the parent keys this component on the question's
 *  pager id, so the typing toggle resets between questions instead of leaking
 *  across them. */
export function QuestionAnswerField({
  question,
  value,
  labelId,
  autoFocus,
  onChange,
  onSubmit,
}: Props) {
  const options = question.options ?? [];
  const isCustom = value.trim().length > 0 && !options.includes(value.trim());
  const [typing, setTyping] = useState(() => options.length > 0 && isCustom);
  // Focus follows an explicit toggle. A pre-filled custom answer opens the
  // textarea too, but must not steal focus when the card first renders —
  // that is what the pager's autoFocus is for.
  const [toggled, setToggled] = useState(false);
  const textareaRef = useRef<HTMLTextAreaElement>(null);

  const textarea = (
    <textarea
      ref={textareaRef}
      required
      rows={options.length > 0 ? 2 : 3}
      aria-labelledby={labelId}
      autoFocus={autoFocus || toggled}
      value={value}
      onChange={(e) => onChange(e.target.value)}
      // Enter advances the pager; Shift+Enter is the newline.
      onKeyDown={(e) => {
        if (!isKey(e, "Enter") || e.shiftKey) return;
        e.preventDefault();
        onSubmit();
      }}
      // The example is the options joined, so replaying it right under
      // those same options would only be noise.
      placeholder={
        options.length === 0 && question.example
          ? `e.g. ${question.example}`
          : "Type your answer"
      }
      className="resize-none rounded-2xl bg-surface-muted px-4 py-3 text-body-lg leading-relaxed text-foreground-emphasis ring-1 ring-separator transition-shadow placeholder:text-foreground-subtle focus:ring-border-strong focus:outline-none"
    />
  );

  if (options.length === 0) {
    const example = question.example;
    // One wrapper whether or not the button shows, so the first keystroke
    // doesn't remount the textarea and drop its focus.
    return (
      <div className="flex flex-col gap-2">
        {textarea}
        {example && !value.trim() ? (
          <Button
            type="button"
            variant="outline"
            size="xs"
            className="self-start"
            aria-label={`Use example: ${example}`}
            onClick={() => {
              onChange(example);
              textareaRef.current?.focus();
            }}
          >
            Use example
          </Button>
        ) : null}
      </div>
    );
  }

  // Choosing an option replaces whatever was typed, so the textarea closes
  // rather than echoing the option's text back as if the user had written it.
  function handleOptionChange(option: string) {
    setTyping(false);
    onChange(option);
  }

  // A second edit adds to the draft rather than replacing it, so the user
  // can build one answer out of several options.
  function handleOptionEdit(option: string) {
    const draft =
      typing && value.trim() ? `${value.trimEnd()}\n${option}` : option;
    onChange(draft);
    setToggled(true);
    setTyping(true);
    textareaRef.current?.focus();
  }

  return (
    <div className="flex flex-col gap-2">
      <QuestionOptionList
        options={options}
        value={value}
        labelId={labelId}
        focusActiveOption={!typing && (autoFocus || toggled)}
        onChange={handleOptionChange}
        onEdit={handleOptionEdit}
        onSubmit={onSubmit}
      />
      {typing ? (
        textarea
      ) : (
        <button
          type="button"
          onClick={() => {
            if (options.includes(value.trim())) onChange("");
            setToggled(true);
            setTyping(true);
          }}
          className="flex items-center gap-2.5 rounded-2xl border border-dashed border-border-base px-4 py-3 text-left text-body-lg text-foreground-tertiary transition-colors hover:border-border-strong hover:text-foreground-body"
        >
          <Icon icon={PencilEdit02Icon} size={16} className="shrink-0" />
          Type something…
        </button>
      )}
    </div>
  );
}
