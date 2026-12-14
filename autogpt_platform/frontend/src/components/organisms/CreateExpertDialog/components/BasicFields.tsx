"use client";

import { Button } from "@/components/atoms/Button/Button";
import { Icon } from "@/components/atoms/Icon/Icon";
import { Input } from "@/components/atoms/Input/Input";
import { Select } from "@/components/atoms/Select/Select";
import { ExpertAvatarPickerView } from "@/components/molecules/ExpertAvatarPicker/ExpertAvatarPicker";
import { ArrowRight02Icon } from "@hugeicons/core-free-icons";
import { CATEGORY_OPTIONS, isCategory, nameExampleFor } from "../categories";
import { ABOUT_MAX_LENGTH, NAME_MAX_LENGTH } from "../helpers";
import type { useCreateExpertDialog } from "../useCreateExpertDialog";

interface Props {
  dialog: ReturnType<typeof useCreateExpertDialog>;
}

export function BasicFields({ dialog }: Props) {
  const { form, update } = dialog;

  return (
    <div className="flex flex-col gap-5">
      <ExpertAvatarPickerView
        name={dialog.trimmedName}
        picker={dialog.avatar}
        layout="inline"
      />
      <Input
        id="create-expert-name"
        label="Name"
        labelVariant="body"
        size="small"
        value={form.name}
        onChange={(event) => update({ name: event.target.value })}
        placeholder={`e.g. ${nameExampleFor(form.category)}`}
        maxLength={NAME_MAX_LENGTH}
        autoComplete="off"
        autoFocus
        wrapperClassName="mb-0"
      />
      <Select
        id="create-expert-role"
        label="Role"
        labelVariant="body"
        size="small"
        value={form.category}
        onValueChange={(value) => {
          if (isCategory(value)) update({ category: value });
        }}
        options={CATEGORY_OPTIONS}
        wrapperClassName="mb-0"
      />
      <Input
        id="create-expert-about"
        type="textarea"
        label="Description"
        labelVariant="body"
        size="small"
        value={form.about}
        onChange={(event) => update({ about: event.target.value })}
        placeholder="What they should work on and how. Optional."
        rows={3}
        maxLength={ABOUT_MAX_LENGTH}
        wrapperClassName="mb-0"
      />
      <Button
        type="button"
        variant="link"
        size="inline"
        rightIcon={<Icon icon={ArrowRight02Icon} size={14} aria-hidden />}
        onClick={() => dialog.openView("advanced")}
        data-stage-focus="basic"
        className="self-start"
      >
        Add more advanced options
      </Button>
    </div>
  );
}
