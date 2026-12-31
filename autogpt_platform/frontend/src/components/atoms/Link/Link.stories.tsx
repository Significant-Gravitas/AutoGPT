import type { Meta, StoryObj } from "@storybook/nextjs";
import { LinkSquare01Icon } from "@hugeicons/core-free-icons";
import { Icon } from "@/components/atoms/Icon/Icon";
import { Text } from "@/components/atoms/Text/Text";
import { Link } from "./Link";

const meta: Meta<typeof Link> = {
  title: "Atoms/Link",
  tags: ["autodocs"],
  component: Link,
  parameters: {
    layout: "centered",
    docs: {
      description: {
        component:
          "Link component that wraps Next.js Link with consistent styling. Use `isExternal` prop for external links which automatically adds `target='_blank'` and `rel='noopener noreferrer'` for security.",
      },
    },
  },
  argTypes: {
    href: {
      control: "text",
      description: "The URL or path to link to",
    },
    variant: {
      control: "select",
      options: ["primary", "secondary"],
      description:
        "Link style variant - primary shows underline on hover, secondary always shows underline",
    },
    isExternal: {
      control: "boolean",
      description: "Whether this is an external link (opens in new tab)",
    },
    children: {
      control: "text",
      description: "Link content",
    },
    className: {
      control: "text",
      description: "Additional CSS classes",
    },
  },
  args: {
    href: "/example",
    children: "Add to library",
    variant: "primary",
    isExternal: false,
  },
};

export default meta;
type Story = StoryObj<typeof meta>;

// Primary variant (default - underline on hover)
export const Primary: Story = {
  args: {
    href: "/library",
    children: "Add to library",
    variant: "primary",
    isExternal: false,
  },
};

// Secondary variant (always underlined)
export const Secondary: Story = {
  args: {
    href: "/library",
    children: "Add to library",
    variant: "secondary",
    isExternal: false,
  },
};

// Basic internal link
export const Internal: Story = {
  args: {
    href: "/library",
    children: "Add to library",
    isExternal: false,
  },
};

// External link
export const External: Story = {
  args: {
    href: "https://github.com/Significant-Gravitas/AutoGPT",
    children: "View on GitHub",
    isExternal: true,
  },
};

/** Inside a small line of text. */
export const Small: Story = {
  render: renderSmall,
};

// Link with icon
export const WithIcon: Story = {
  args: {
    href: "https://docs.autogpt.net",
    children: (
      <span className="inline-flex items-center gap-1">
        Documentation{" "}
        <Icon aria-hidden icon={LinkSquare01Icon} className="h-3 w-3" />
      </span>
    ),
    isExternal: true,
  },
};

// Variant comparison
export const AllVariants: Story = {
  render: renderVariantComparison,
};

// Render functions as function declarations
function renderSmall() {
  return (
    <Text variant="small" tone="secondary">
      This address already has an account.{" "}
      <Link href="/login" variant="secondary" size="small">
        Sign in
      </Link>{" "}
      to open your invitation.
    </Text>
  );
}

function renderVariantComparison() {
  return (
    <div className="space-y-4">
      <div className="flex flex-wrap gap-4">
        <Link href="/dashboard" variant="primary">
          Primary link
        </Link>
        <Link href="/settings" variant="secondary">
          Secondary link
        </Link>
      </div>
    </div>
  );
}
