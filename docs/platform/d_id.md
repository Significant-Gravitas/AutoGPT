---
description: Find a voice ID from ElevenLabs, Microsoft Azure or Amazon Polly to enter in the voice_id field of AutoGPT's D-ID talking avatar block.
layout:
  description:
    visible: false
---

# Find available voices for D-ID

1. **ElevenLabs**
   - List the ElevenLabs voices with D-ID's [Get Voices](https://docs.d-id.com/reference/voices) request, with `provider` set to `elevenlabs`, and select one
   - Copy the voice's id
   - Use it as a string in the voice_id field in the CreateTalkingAvatarClip Block

2. **Microsoft Azure Voices**
    - Select any voice from the voice gallery: https://speech.microsoft.com/portal/voicegallery
    - Click on the "Sample code" tab on the right
    - Copy the voice name, for example: config.SpeechSynthesisVoiceName ="en-GB-AbbiNeural"
    - Use this string en-GB-AbbiNeural in the voice_id field in the CreateTalkingAvatarClip Block

3. **Amazon Polly Voices**
    - Select any voice from the voice list: https://docs.aws.amazon.com/polly/latest/dg/available-voices.html
    - Copy the voice name / ID
    - Use it as string in the voice_id field in the CreateTalkingAvatarClip Block