---
description: Create a video of a HeyGen avatar speaking your script, using your own HeyGen API key; HeyGen bills each video to your HeyGen account.
layout:
  description:
    visible: false
---

# HeyGen Avatar Video
<!-- MANUAL: file_description -->
Create avatar videos with HeyGen, using your own HeyGen API key.
<!-- END MANUAL -->

## Create HeyGen Avatar Video

### What it is
Creates a video of a HeyGen avatar speaking your script.

### How it works
<!-- MANUAL: how_it_works -->
The block asks HeyGen's v3 API to render the video (`POST /v3/videos` with `type: "avatar"`), then checks on it (`GET /v3/videos/{video_id}`) every `polling_interval` seconds, up to `max_polling_attempts` times: about 15 minutes with the defaults, and never more than 23 minutes. A check that doesn't reach HeyGen is skipped, not counted as a failure. When the video is ready, the block saves it and outputs it as `video_url`. `voice_id` and `title` are sent only when you set them, so an empty `voice_id` uses the avatar's default voice.

It runs on your own HeyGen API key, which you create at [platform.heygen.com/api-keys](https://platform.heygen.com/api-keys). HeyGen bills each video to your HeyGen account, and the block costs no AutoGPT credits. If HeyGen rejects the key or the request, or fails to render the video, the block fails with HeyGen's reason. Once the video exists, every error names its ID, so you can find it in your HeyGen account: if it isn't ready after the last check, it may still finish there.
<!-- END MANUAL -->

### Inputs

| Input | Description | Type | Required |
|-------|-------------|------|----------|
| avatar_id | The ID of the HeyGen avatar look to use. HeyGen shows it with each look on your Avatars page. | str | Yes |
| script | The script the avatar will speak | str | Yes |
| voice_id | The ID of a voice from HeyGen's voice library. Leave empty to use the avatar's default voice. | str | No |
| title | A title for the video in your HeyGen account | str | No |
| resolution | Output video resolution. 4k works only with digital twin and studio avatars. | "4k" \| "1080p" \| "720p" | No |
| aspect_ratio | Output video aspect ratio. Auto keeps the avatar's own. | "auto" \| "16:9" \| "9:16" \| "4:5" \| "5:4" \| "1:1" | No |
| output_format | Output file format. webm gives a transparent background and needs an avatar that supports it. | "mp4" \| "webm" | No |
| max_polling_attempts | How many times to check whether the video is ready before giving up. The block waits 23 minutes at most. | int | No |
| polling_interval | Seconds between checks on whether the video is ready | int | No |

### Outputs

| Output | Description | Type |
|--------|-------------|------|
| error | Error message if the operation failed | str |
| video_url | The created video | str |

### Possible use case
<!-- MANUAL: use_case -->
**Marketing Video Generation**: Turn a product description into a branded avatar video for social or ad campaigns without hiring on-camera talent.

**Localized Training Content**: Run the same script across different avatars and voices to produce region- or language-specific onboarding and training videos.

**Automated Personalized Outreach**: Feed a workflow-generated script (e.g. a lead's name and offer) into the block to produce a personalized avatar video at scale for sales or customer outreach.
<!-- END MANUAL -->

---
