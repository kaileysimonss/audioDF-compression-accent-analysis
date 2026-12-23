# Codecs

Makes the three versions of every clip in the manifest (original, Opus 12 kbps and G.711) as WAV files the detectors can read.

## Inputs

- `data/interim/manifest.csv` from `src/data/`
- `configs/config.yaml`: `codecs.*`
- **ffmpeg**, installed on the system with Opus support (`brew install ffmpeg` on macOS). Check with `ffmpeg -encoders | grep -E "libopus|pcm_mulaw"`.

## Script

### `apply_codecs.py`

Options:

```
--codec original | opus_12k | g711 | all     # default all
```

For each clip in the manifest, and for each selected codec:

1. **`original`:** convert the raw file to **16 kHz, mono, 16-bit WAV**. Both detectors expect 16 kHz input. This is the reference version, and both codecs start from this file, not from the raw download, so all three versions begin from the same audio.
2. **`opus_12k`:** encode the original WAV to Opus at 12 kbps, then decode it straight back to 16 kHz mono WAV.
   ```
   ffmpeg -i original.wav -c:a libopus -b:a 12k -application voip tmp.opus
   ffmpeg -i tmp.opus -ar 16000 -ac 1 -c:a pcm_s16le opus_12k.wav
   ```
3. **`g711`:** downsample the original WAV to 8 kHz and encode it as G.711 μ-law, then decode and upsample back to 16 kHz WAV.
   ```
   ffmpeg -i original.wav -ar 8000 -ac 1 -c:a pcm_mulaw tmp.wav
   ffmpeg -i tmp.wav -ar 16000 -ac 1 -c:a pcm_s16le g711.wav
   ```
4. Delete the temporary files. Only the decoded WAVs are kept.

Read the bitrate, μ-law vs A-law and other settings from `configs/config.yaml` rather than hardcoding them.

**Output:** `data/processed/<codec>/<clip_id>.wav`, the same `clip_id` in all three folders.

**Practical points:**

- **Resumable:** skip a file if it already exists, so a crash halfway doesn't mean starting over. Add `--force` to redo files.
- **Parallel:** clips are independent, so run them in parallel (for example with `concurrent.futures`). This step can take a while for thousands of clips.
- **Check at the end:** every manifest clip should have all three files, and each compressed file should be about as long as its original (within ~0.05 s). Print any that are missing or differ, and stop with an error if there are any.

## Decisions to confirm

- **G.711 is a bandwidth change as well as compression.** Going down to 8 kHz removes everything above 4 kHz, the way a phone call does. The detectors then see 16 kHz audio with no high frequencies. That's realistic for phone audio, but the paper should say the G.711 effect includes this bandwidth loss and isn't only codec artefacts.
- **μ-law or A-law.** μ-law is the North American and Japanese standard, A-law the European one. They're very similar. The config currently says μ-law; the team should confirm.
- **Opus settings.** `-application voip` tunes Opus for speech, as voice-message apps do. Opus uses variable bitrate by default, so 12 kbps is an average. If agreed, add the application mode to `configs/config.yaml` so it's recorded.
- **Loudness.** The plan above doesn't change loudness. Keep it that way unless a detector turns out to be sensitive to volume. If loudness normalization is added, apply it to the original before any codec, so all three versions get it.
