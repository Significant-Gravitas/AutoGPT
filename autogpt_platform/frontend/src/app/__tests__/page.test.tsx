import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, test } from "vitest";
import Page from "../page";

describe("/", () => {
  test("serves the Organization node agpt.co publishes, field for field", () => {
    const html = renderToStaticMarkup(<Page />);

    const [, json] =
      html.match(/<script type="application\/ld\+json">(.*?)<\/script>/) ?? [];
    expect(JSON.parse(json ?? "null")).toEqual({
      "@context": "https://schema.org",
      "@type": "Organization",
      "@id": "https://agpt.co/#organization",
      name: "AutoGPT",
      legalName: "Determinist Ltd",
      url: "https://agpt.co/",
      logo: {
        "@type": "ImageObject",
        "@id": "https://agpt.co/#logo",
        url: "https://agpt.co/logo.png",
        width: 790,
        height: 356,
      },
      address: {
        "@type": "PostalAddress",
        streetAddress: "3rd Floor 1 Ashley Road",
        addressLocality: "Altrincham",
        addressRegion: "Cheshire",
        postalCode: "WA14 2DT",
        addressCountry: "GB",
      },
      contactPoint: [
        {
          "@type": "ContactPoint",
          contactType: "customer support",
          email: "contact@agpt.co",
        },
        {
          "@type": "ContactPoint",
          contactType: "sales",
          email: "sales@agpt.co",
        },
      ],
      sameAs: [
        "https://github.com/Significant-Gravitas/AutoGPT",
        "https://discord.gg/autogpt",
        "https://x.com/Auto_GPT",
        "https://www.reddit.com/r/AutoGPT/",
        "https://www.linkedin.com/company/autogptofficial/",
        "https://www.youtube.com/@A_GPT",
      ],
    });
  });
});
