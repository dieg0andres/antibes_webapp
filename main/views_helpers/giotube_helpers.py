from datetime import datetime
from pathlib import Path
from time import monotonic

from django.conf import settings
from django.templatetags.static import static

from .video_duration import video_duration


VIDEO_EXTENSIONS = {'.mp4', '.mov', '.m4v', '.webm', '.ogg'}
THUMBNAIL_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.webp'}


def build_giotube_playlist():
    video_dir = Path(settings.MEDIA_ROOT) / 'videos'
    thumbnail_dir = Path(settings.MEDIA_ROOT) / 'thumbnails'
    placeholder = static('main/antibes.svg')

    if not video_dir.exists():
        return []

    videos = []
    # Bound the total time spent probing any WebM or Ogg clips on a cold load.
    probe_deadline = monotonic() + 1
    for video_file in sorted(video_dir.iterdir(), key=lambda p: p.name.lower()):
        if not video_file.is_file() or video_file.suffix.lower() not in VIDEO_EXTENSIONS:
            continue

        info = video_file.stat()

        thumbnail_url = placeholder
        if thumbnail_dir.exists():
            for ext in THUMBNAIL_EXTENSIONS:
                candidate = thumbnail_dir / f'{video_file.stem}{ext}'
                if candidate.exists():
                    thumbnail_url = f'{settings.MEDIA_URL}thumbnails/{candidate.name}'
                    break

        videos.append({
            'title': video_file.stem.replace('_', ' ').title(),
            'video_url': f'{settings.MEDIA_URL}videos/{video_file.name}',
            'thumbnail_url': thumbnail_url,
            'date': datetime.fromtimestamp(info.st_mtime).strftime('%b %d, %Y'),
            'duration': video_duration(video_file, info, probe_deadline),
        })

    return videos

