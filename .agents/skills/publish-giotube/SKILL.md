---
name: publish-giotube
description: Prepare, improve, preview or replace videos and thumbnails for /giotube/ in antibes_webapp. Use for MacBook Pro previews and approved GioTube media uploads to Raspberry Pi 5 (P1).
---

# Publish a GioTube video

This skill belongs to `antibes_webapp`. The [playlist](../../../main/views_helpers/giotube_helpers.py)
reads local files on each request. A media update needs no Git push, database
change, static collection or restart. YouTube is a separate destination.

## Decide what to change

- Identify the source, requested edits, destination and any pending review.
  A preview stays local. For a replacement, identify the exact existing entry
  and keep its title, URL, approved artwork and unaffected tracks unless asked
  to change them. A poster-only update leaves the video untouched.
- **Cinematic effects are off by default.** Apply them only when the user
  requests or approves them for this clip. Keep the original framing and
  timing during routine cleanup. Skip effects without asking on ordinary uploads.
- The P1 playlist and direct media URLs are public without sign-in. Before
  publishing, verify authorization to share the clip and artwork publicly.
  Use existing approvals within their scope. Clarify unresolved audience,
  rights or review questions, especially for school recordings and music.

## Prepare the Mac preview

Follow [AGENTS.md](../../../AGENTS.md) for a task worktree. Preserve the source
and keep backups outside served directories. Check the Mac library for name
collisions across extensions and case. Check P1 separately before publishing.
The libraries differ. Never mirror or prune them.

Use a URL-safe stem such as `Coastal_Walk`. GioTube converts underscores to
spaces, title-cases the name, sorts alphabetically and displays the file
modification date. Match the stem exactly on Linux and keep one poster per
stem. Use `media/videos/$stem.mp4` and `media/thumbnails/$stem.png` for new pairs.

Inspect streams, rotation, frame timing, color and duration with `ffprobe`.
Watch representative scenes and listen at quiet and loud moments. Keep good
streams intact. For a single unedited H.264 video with optional AAC audio,
set `source_file` and `stem` and run from the worktree root. Use a fresh output
path for every revision. Adapt the mapping if other tracks need preserving.

```bash
(
  set -eu
  output="media/videos/${stem:?}.mp4"
  if [ -e "$output" ] || [ -L "$output" ]; then
    echo "Preview path already in use. Choose a fresh path." >&2
    exit 1
  fi
  ffmpeg -nostdin -n -i "$source_file" -map 0:V:0 -map '0:a:0?' \
    -map_metadata -1 -map_chapters -1 -c copy -movflags +faststart "$output"
  test -s "$output"
)
```

### Improve quality where useful

- For **audio cleanup**, measure speech and loud passages separately, including
  loudness and true peaks. Reduce rumble, hiss or isolated noises conservatively.
  Level quiet phrases and normalize speech with headroom for sudden sounds.
  Check for clipping, pumping and lost syllables. Preserve natural ambience
  and silence. Skip speech processing for clips without dialogue.
- For **picture cleanup**, correct exposure, white balance and color casts.
  Use gentle noise reduction before selective sharpening. Check faces,
  fine texture and movement for halos, smearing or flicker. Preserve aspect
  ratio, orientation and frame timing. Never invent facial details in footage.
- For **approved cinematic effects** such as a zoom or spotlight, choose the
  subject, timing and intensity from this clip. Ease transitions, track motion
  and check framing. For a spotlight, soften the edges, dim the background
  gradually and restore normal light at the chosen cue. Review the lead-in,
  the effect itself and the return to the original view.

Render from the best available source. Re-encode only the streams that need
edits or conversion. For a visual revision, carry forward the approved audio
with `-c:a copy` when compatible. Compare copied streams with FFmpeg stream
hashes. Decode the final export and check sync, intended duration, transitions,
browser compatibility and absence of device or location metadata.

### Choose or create the poster

Use supplied artwork or choose a clear, representative frame. For an
AI-enhanced thumbnail, use the imagegen skill with the actual frame as a
reference. Preserve likeness, disclose reconstructed details and show the
draft for approval before publishing it. Keep an approved poster for video-only edits.
The [player and card](../../../main/templates/main/giotube.html) share the
poster. Compose for 16:9 and leave the bottom-right format badge clear.

### Check locally

Confirm Git ignores the media. Run `source .venv/bin/activate` and
`unset SQLITE_PATH` before Django commands. Run
`python manage.py check` and preview `/giotube/` on an unused loopback port.
Select the card, check the title and poster at phone size, and play the clip.
Django may return the full file for a range request. Test seeking on P1.
Honor pending reviews. Preserve the verified media in the main Mac library
when requested, before worktree cleanup. Keep private assets out of Git.

## Publish approved files to P1

1. Use verified SSH to `diegogalindo@pi5_1.antibesln.com`. Confirm the live
   playlist, free space and service directory
   `/home/diegogalindo/my_stuff/01_Projects/antibes_webapp`.
2. Transfer only approved changes with `scp -p` to a private `mktemp -d`
   directory outside the web root on the same filesystem. Compare Mac
   `shasum -a 256` with Pi `sha256sum` for each file. Match existing permissions.
3. For a new pair, install the PNG first and MP4 last with `ln -T` on P1,
   without overwriting existing files. The video makes the card visible.
   For replacements on either machine, preserve and verify a private backup,
   recheck the target hash and atomically replace each changed file on the
   same filesystem. Stop on unexpected changes. Keep the previous version.
4. Compare final hashes to the approved Mac files before removing staged
   copies. If interrupted, inspect the live state before retrying and report
   partial changes. Leave unrelated files and services alone.

## Refresh and verify

After verifying replacements on P1, open Cloudflare for `antibesln.com`.
Use **Caching → Configuration → Custom Purge → URL** for only the replaced
files and their previously shared cached URLs. Never purge the entire site.
Report if a refresh is unavailable.

Run `ops/verify-webapp --assets` on P1. From the Mac checkout containing the
approved exports, run the [read-only verifier](scripts/verify_media.py) with
the files to check. For a single-file update, pass only that path.

```bash
python .agents/skills/publish-giotube/scripts/verify_media.py \
  "media/videos/$stem.mp4" "media/thumbnails/$stem.png"
```

It compares the full public response to the local SHA-256 and tests a video
byte range for HTTP 206 and matching bytes. If a browser retains an old copy,
use `--versioned` to check and share a fresh link. Verify the original URL
separately and report any remaining mismatch.

Open [GioTube](https://app.antibesln.com/giotube/) and check for one matching
card, correct poster, playback and seeking. Review changed moments from the
public stream. Report the library and video links, edits, checks, retained
backup and any limitations.
