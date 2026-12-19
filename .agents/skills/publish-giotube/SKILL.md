---
name: publish-giotube
description: Prepare a local video and matching thumbnail for Antibes GioTube, preview them on the MacBook Pro, and publish approved media to Raspberry Pi 5 (P1). Use for adding clips to /giotube/ or updating their artwork.
---

# Publish a GioTube video

[GioTube](../../../main/views_helpers/giotube_helpers.py) scans the filesystem
on each request. A media upload needs no application release, Git push,
database change, static collection or service restart. A YouTube upload
is a separate action.

## Prepare on the MacBook Pro

Follow [AGENTS.md](../../../AGENTS.md) for the isolated task worktree.
Keep the source intact. Check the main Mac and P1 libraries for collisions
across extensions and capitalization. The two libraries differ, so transfer
only the selected files. Never mirror or prune the directories.

Use a simple stem such as `Winter_Show_2026`. Underscores become spaces,
words are title-cased and the list sorts alphabetically. Match capitalization
exactly on Linux. The file modification time supplies the displayed date.
Use one thumbnail per stem to avoid ambiguous artwork.

Inspect streams, orientation and duration with `ffprobe`. For compatible
H.264 and optional AAC, package the original streams in a web-ready MP4.
With `source_file` and `stem` set, run from the task root.

```bash
ffmpeg -nostdin -n -i "$source_file" -map 0:v:0 -map '0:a:0?' \
  -map_metadata -1 -map_chapters -1 -c copy -movflags +faststart \
  "media/videos/$stem.mp4"
```

Check the result for device or location metadata. For other codecs, choose a
browser-compatible conversion as needed. Check duration, orientation and sound.
For stream copies compare the source and output with FFmpeg stream hashes.

Choose a clear frame from the action for `media/thumbnails/$stem.png`.
The [player and card](../../../main/templates/main/giotube.html) share the poster.
Use a 16:9 composition with space for the lower-right format badge.
Show requested drafts before finalizing. Flag any AI reconstruction of faces.

## Preview and confirm the destination

Confirm both files are ignored by Git. Follow the worktree environment
instructions, run `python manage.py check` and test `/giotube/` on an unused
loopback port. Select the card, verify the title and poster on a small screen,
and play the clip. Django's development media view may serve the whole file
for a range request. Verify seeking separately on P1.

For a persistent Mac library update, copy the verified pair into the main
checkout's ignored media directories before removing the worktree. Keep
review materials outside the library. Never commit private media.

Both the P1 playlist and direct media URLs are public without sign-in.
Before publishing, confirm the user authorized public sharing of the clip
and artwork. Clarify any uncertainty about the audience or permissions,
especially for school recordings or music. Respect any pending review.

## Publish approved media to P1

1. Use the existing verified SSH connection to `diegogalindo@pi5_1.antibesln.com`.
   Check the live playlist and the service working directory
   `/home/diegogalindo/my_stuff/01_Projects/antibes_webapp`. Verify space,
   target directories and filenames. Avoid overwriting existing files.
2. Stage just the approved files with `scp -p` in a private `mktemp -d`
   directory outside the web root on the same filesystem. Compare Mac
   `shasum -a 256` with Pi `sha256sum` for both before publishing.
3. Match existing media permissions. For a new pair use `ln -T` on P1 to
   link each complete staged file to its exact final path without overwrite.
   Publish the PNG under `media/thumbnails/` first and the MP4 under
   `media/videos/` last. The MP4 makes the card visible immediately.
   For a requested replacement, verify the exact target and preserve the
   previous file privately. Account for cached copies of reused URLs.
4. Verify both final hashes before removing only this task's staged copies.
   If interrupted, inspect what is already live against the expected hashes
   before retrying. Report any partial publication.

Run `ops/verify-webapp --assets` on P1. At
[the public library](https://app.antibesln.com/giotube/) check for exactly
one matching entry, the intended poster, playback and seeking. Verify the
direct video URL returns HTTP 206 for a byte range. Report the library and
video links, verification results and any remaining work.
