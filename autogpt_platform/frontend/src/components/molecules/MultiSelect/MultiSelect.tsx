"use client";

import { Badge } from "@/components/atoms/Badge/Badge";
import { Text } from "@/components/atoms/Text/Text";
import {
  Command,
  CommandItem,
  CommandEmpty,
  CommandList,
} from "./components/Command";
import { FieldItem } from "./components/FieldItem";
import { FieldTrigger } from "./components/FieldTrigger";
import {
  MultiSelectContext,
  useMultiSelect,
  type ChosenValue,
} from "./components/multi-select-context";
import { useFieldBehaviour } from "./components/useFieldBehaviour";
import { callBoth, matchesText } from "./helpers";
import { cn } from "@/lib/utils";
import { Command as CommandPrimitive } from "cmdk";
import { Cancel01Icon, Tick02Icon } from "@hugeicons/core-free-icons";
import { Icon } from "@/components/atoms/Icon/Icon";
import React, { KeyboardEvent, forwardRef, useCallback, useState } from "react";
import { isKey } from "@/lib/keyboard";

type MultiSelectorProps = {
  values: string[];
  onValuesChange: (value: string[]) => void;
  loop?: boolean;
  /** `field`: chips with a large ✕ and rows with tick boxes, and a list that
   *  is part of the page and pushes what is under it down. */
  variant?: "form" | "field";
  /** With ids as values: what a chosen one is called (`field` only). */
  describeValue?: (value: string) => ChosenValue;
  /** The list stays, as in a panel or a drawer of its own (`field` only). */
  alwaysOpen?: boolean;
} & React.ComponentPropsWithoutRef<typeof CommandPrimitive>;

function describeAsIs(value: string): ChosenValue {
  return { label: value };
}

const MultiSelector = forwardRef<HTMLDivElement, MultiSelectorProps>(
  (
    {
      values: value,
      onValuesChange: onValueChange,
      loop = false,
      variant = "form",
      describeValue = describeAsIs,
      alwaysOpen = false,
      className,
      children,
      dir,
      ...props
    },
    ref,
  ) => {
    const [inputValue, setInputValue] = useState("");
    const [isOpened, setOpen] = useState<boolean>(false);
    const isField = variant === "field";
    const open = isOpened || (isField && alwaysOpen);
    const [activeIndex, setActiveIndex] = useState<number>(-1);

    const onValueChangeHandler = useCallback(
      (val: string) => {
        // The mark is on a place in the row, which another chip may take now.
        if (isField) setActiveIndex(-1);
        if (value.includes(val)) {
          onValueChange(value.filter((item) => item !== val));
        } else {
          onValueChange([...value, val]);
        }
      },
      [value, onValueChange, isField],
    );

    const handleKeyDown = useCallback(
      (e: KeyboardEvent<HTMLDivElement>) => {
        const moveNext = () => {
          const nextIndex = activeIndex + 1;
          setActiveIndex(
            nextIndex > value.length - 1 ? (loop ? 0 : -1) : nextIndex,
          );
        };

        const movePrev = () => {
          const prevIndex = activeIndex - 1;
          setActiveIndex(prevIndex < 0 ? value.length - 1 : prevIndex);
        };

        if (isKey(e, "Backspace", "Delete") && value.length > 0) {
          if (inputValue.length === 0) {
            if (activeIndex !== -1 && activeIndex < value.length) {
              onValueChange(
                value.filter((item) => item !== value[activeIndex]),
              );
              const newIndex = activeIndex - 1 < 0 ? 0 : activeIndex - 1;
              setActiveIndex(newIndex);
            } else {
              onValueChange(
                value.filter((item) => item !== value[value.length - 1]),
              );
            }
          }
        } else if (isKey(e, "Enter")) {
          setOpen(true);
        } else if (isKey(e, "Escape")) {
          if (activeIndex !== -1) {
            setActiveIndex(-1);
          } else {
            setOpen(false);
          }
        } else if (dir === "rtl") {
          if (isKey(e, "ArrowRight")) {
            movePrev();
          } else if (isKey(e, "ArrowLeft") && (activeIndex !== -1 || loop)) {
            moveNext();
          }
        } else {
          if (isKey(e, "ArrowLeft")) {
            movePrev();
          } else if (isKey(e, "ArrowRight") && (activeIndex !== -1 || loop)) {
            moveNext();
          }
        }
      },
      [value, inputValue, activeIndex, loop, onValueChange, dir],
    );

    const fieldBehaviour = useFieldBehaviour({
      isField,
      value,
      onValuesChange: onValueChange,
      inputValue,
      activeIndex,
      setActiveIndex,
      open,
      setOpen,
      isRightToLeft: dir === "rtl",
    });
    const fieldProps = isField && {
      onKeyDown: callBoth(props.onKeyDown, fieldBehaviour.onKeyDown),
      onFocus: callBoth(props.onFocus, fieldBehaviour.onFocus),
      onBlur: callBoth(props.onBlur, fieldBehaviour.onBlur),
      // Each row decides for itself: cmdk's own filter also sorts, and puts
      // the rows that can't be picked first.
      shouldFilter: false,
    };

    return (
      <MultiSelectContext.Provider
        value={{
          value,
          onValueChange: onValueChangeHandler,
          open,
          setOpen,
          inputValue,
          setInputValue,
          activeIndex,
          setActiveIndex,
          isField,
          describeValue,
        }}
      >
        <Command
          ref={ref}
          onKeyDown={handleKeyDown}
          data-slot="multi-select"
          className={cn(
            "flex flex-col overflow-visible bg-transparent",
            className,
          )}
          dir={dir}
          {...props}
          {...fieldProps}
        >
          {children}
        </Command>
      </MultiSelectContext.Provider>
    );
  },
);

MultiSelector.displayName = "MultiSelector";

const MultiSelectorTrigger = forwardRef<
  HTMLDivElement,
  React.HTMLAttributes<HTMLDivElement>
>(({ className, children, ...props }, ref) => {
  const { value, onValueChange, activeIndex, isField } = useMultiSelect();

  const mousePreventDefault = useCallback((e: React.MouseEvent) => {
    e.preventDefault();
    e.stopPropagation();
  }, []);

  if (isField) {
    return (
      <FieldTrigger ref={ref} className={className} {...props}>
        {children}
      </FieldTrigger>
    );
  }

  return (
    <div
      ref={ref}
      data-slot="multi-select-trigger"
      className={cn(
        "agpt-border-input agpt-shadow-input flex flex-wrap gap-1 rounded-lg bg-canvas px-3 py-2 pl-1 text-body leading-5",
        className,
      )}
      {...props}
    >
      {value.map((item, index) => (
        <Badge
          key={item}
          className={cn(
            "flex items-center gap-1 rounded-xl px-1 pl-2",
            activeIndex === index && "ring-2 ring-foreground-tertiary",
          )}
          variant="secondary"
        >
          <Text
            variant="small"
            weight="semibold"
            leading="4"
            as="span"
            tone="inherit"
            data-slot="multi-select-badge-label"
          >
            {item}
          </Text>
          <button
            data-slot="multi-select-remove"
            aria-label={`Remove ${item} option`}
            aria-roledescription="button to remove option"
            type="button"
            onMouseDown={mousePreventDefault}
            onClick={() => onValueChange(item)}
          >
            <span data-slot="multi-select-remove-label" className="sr-only">
              Remove {item} option
            </span>
            <Icon
              aria-hidden
              icon={Cancel01Icon}
              data-slot="multi-select-remove-icon"
              className="h-4 w-4 hover:text-error"
            />
          </button>
        </Badge>
      ))}
      {children}
    </div>
  );
});

MultiSelectorTrigger.displayName = "MultiSelectorTrigger";

const MultiSelectorInput = forwardRef<
  React.ElementRef<typeof CommandPrimitive.Input>,
  React.ComponentPropsWithoutRef<typeof CommandPrimitive.Input>
>(({ className, ...props }, ref) => {
  const {
    setOpen,
    inputValue,
    setInputValue,
    activeIndex,
    setActiveIndex,
    isField,
  } = useMultiSelect();

  if (isField) {
    return (
      <CommandPrimitive.Input
        data-slot="multi-select-input"
        {...props}
        ref={ref}
        value={inputValue}
        // Typing always lands, also while a chip is marked.
        onValueChange={callBoth(props.onValueChange, (text: string) => {
          setActiveIndex(-1);
          setInputValue(text);
          setOpen(true);
        })}
        onFocus={callBoth(props.onFocus, () => setOpen(true))}
        onClick={callBoth(props.onClick, () => {
          setActiveIndex(-1);
          setOpen(true);
        })}
        className={cn(
          "h-8 min-w-32 flex-1 bg-transparent px-2 outline-none placeholder:text-placeholder max-md:h-9",
          className,
          activeIndex !== -1 && "caret-transparent",
        )}
      />
    );
  }

  return (
    <CommandPrimitive.Input
      data-slot="multi-select-input"
      {...props}
      ref={ref}
      value={inputValue}
      onValueChange={activeIndex === -1 ? setInputValue : undefined}
      onBlur={() => setOpen(false)}
      onFocus={() => setOpen(true)}
      onClick={() => setActiveIndex(-1)}
      className={cn(
        "ml-2 flex-1 bg-transparent outline-none placeholder:text-foreground-tertiary",
        className,
        activeIndex !== -1 && "caret-transparent",
      )}
    />
  );
});

MultiSelectorInput.displayName = "MultiSelectorInput";

const MultiSelectorContent = forwardRef<
  HTMLDivElement,
  React.HTMLAttributes<HTMLDivElement>
>(({ children, className }, ref) => {
  const { open, isField } = useMultiSelect();
  if (isField && !open) return null;
  return (
    <div
      ref={ref}
      data-slot="multi-select-content"
      className={cn("relative mt-2", className)}
    >
      {open && children}
    </div>
  );
});

MultiSelectorContent.displayName = "MultiSelectorContent";

const FORM_LIST =
  "absolute top-0 z-raised scrollbar-thin flex w-full scrollbar-thumb-foreground-tertiary scrollbar-track-transparent flex-col gap-2 rounded-md border border-surface-hover bg-canvas p-2 shadow-md transition-colors scrollbar-thumb-rounded-lg";
const FIELD_LIST =
  "scrollbar-thin overscroll-contain rounded-xl border border-border-base bg-surface p-1 scrollbar-thumb-foreground-tertiary scrollbar-track-transparent scrollbar-thumb-rounded-lg";

const MultiSelectorList = forwardRef<
  React.ElementRef<typeof CommandPrimitive.List>,
  React.ComponentPropsWithoutRef<typeof CommandPrimitive.List> & {
    /** Said in the list's place when nothing matches what is typed. */
    emptyText?: string | ((typed: string) => string);
    /** What the list is of, for a screen reader (`field` only). */
    label?: string;
  }
>(({ className, children, emptyText = "No results found", label }, ref) => {
  const { inputValue, isField } = useMultiSelect();
  // A press on a field's list, its scrollbar included, leaves the typing where
  // it is.
  const field = isField && {
    label,
    onMouseDown: (e: React.MouseEvent) => e.preventDefault(),
  };
  return (
    <CommandList
      ref={ref}
      data-slot="multi-select-list"
      {...field}
      className={cn(isField ? FIELD_LIST : FORM_LIST, className)}
    >
      {children}
      <CommandEmpty data-slot="multi-select-empty">
        <Text
          variant="body"
          leading="5"
          as="span"
          data-slot="multi-select-empty-text"
          tone="muted"
          className="block"
        >
          {isField && inputValue === ""
            ? "Nothing to choose from"
            : typeof emptyText === "string"
              ? emptyText
              : emptyText(inputValue)}
        </Text>
      </CommandEmpty>
    </CommandList>
  );
});

MultiSelectorList.displayName = "MultiSelectorList";

const MultiSelectorItem = forwardRef<
  React.ElementRef<typeof CommandPrimitive.Item>,
  {
    value: string;
    /** What typing matches, where the value is an id (`field` only). */
    searchText?: string;
    /** Drawn like a row that is off, but it still reacts: one that is ticked
     *  and can only be taken off (`field` only). */
    isDimmed?: boolean;
  } & React.ComponentPropsWithoutRef<typeof CommandPrimitive.Item>
>(({ className, value, searchText, isDimmed, children, ...props }, ref) => {
  const {
    value: Options,
    onValueChange,
    inputValue,
    setInputValue,
    isField,
  } = useMultiSelect();

  const mousePreventDefault = useCallback((e: React.MouseEvent) => {
    e.preventDefault();
    e.stopPropagation();
  }, []);

  const isIncluded = Options.includes(value);

  if (isField) {
    if (!matchesText(searchText ?? value, inputValue)) return null;
    return (
      <FieldItem
        ref={ref}
        {...props}
        value={value}
        isPicked={isIncluded}
        isDimmed={isDimmed}
        onSelect={callBoth(props.onSelect, () => {
          onValueChange(value);
          setInputValue("");
        })}
        className={className}
      >
        {children}
      </FieldItem>
    );
  }

  return (
    <CommandItem
      ref={ref}
      data-slot="multi-select-item"
      {...props}
      onSelect={() => {
        onValueChange(value);
        setInputValue("");
      }}
      className={cn(
        "flex cursor-pointer justify-between rounded-md px-2 py-1 transition-colors",
        className,
        isIncluded && "cursor-default opacity-50",
        props.disabled && "cursor-not-allowed opacity-50",
      )}
      onMouseDown={mousePreventDefault}
    >
      <Text
        variant="body"
        leading="5"
        as="span"
        tone="inherit"
        data-slot="multi-select-item-label"
      >
        {children}
      </Text>
      {isIncluded && (
        <Icon
          aria-hidden
          icon={Tick02Icon}
          data-slot="multi-select-item-check"
          className="h-4 w-4"
        />
      )}
    </CommandItem>
  );
});

MultiSelectorItem.displayName = "MultiSelectorItem";

export {
  MultiSelector,
  MultiSelectorTrigger,
  MultiSelectorInput,
  MultiSelectorContent,
  MultiSelectorList,
  MultiSelectorItem,
};
