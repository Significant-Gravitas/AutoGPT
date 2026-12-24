---
description: Generate AI videos with FAL.ai models.
layout:
  description:
    visible: false
---

# Fal AI Video Generator
<!-- MANUAL: file_description -->
Blocks for generating AI videos using FAL.ai models.
<!-- END MANUAL -->

[fal on AutoGPT](https://agpt.co/integrations/fal/)

## AI Video Generator

### What it is
Generate videos using FAL AI models.

### How it works
<!-- MANUAL: how_it_works -->
This block generates videos from text prompts using FAL.ai's video generation models: LTX-2.5 Fast (the default, 1080p with sound) and Veo 3. Describe the video you want and set its length, 6 seconds by default. LTX-2.5 Fast makes 6 to 20 seconds in steps of 2 and Veo 3 makes 4, 6 or 8; any other length runs at the nearest one the model makes.

The generated video URL is returned along with progress logs for monitoring longer generation jobs.
<!-- END MANUAL -->

### Inputs

| Input | Description | Type | Required |
|-------|-------------|------|----------|
| prompt | Description of the video to generate. | str | Yes |
| model | The FAL model to use for video generation. | "lightricks/ltx-2.5/text-to-video/fast" \| "fal-ai/veo3" | No |
| duration | Video length in seconds: 6 to 20 in steps of 2 on LTX-2.5 Fast, 4, 6 or 8 on Veo 3. Any other length runs at the nearest one. | int | No |

### Outputs

| Output | Description | Type |
|--------|-------------|------|
| error | Error message if video generation failed. | str |
| video_url | The URL of the generated video. | str |
| logs | Generation progress logs. | List[str] |

### Possible use case
<!-- MANUAL: use_case -->
**Content Creation**: Generate video clips for social media, ads, or creative projects.

**Visualization**: Create visual representations of concepts, products, or stories.

**Prototyping**: Generate video mockups for creative ideation and storyboarding.
<!-- END MANUAL -->

---
