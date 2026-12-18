"""Rebuild the offline Bridge place index from public files, never from photos.

Run with Shapely 2.1.2 and a directory containing these four downloads.
Only this optional rebuild needs Shapely. The dashboard uses the bundled index.

cities15000.zip   https://download.geonames.org/export/dump/cities15000.zip
countryInfo.txt   https://download.geonames.org/export/dump/countryInfo.txt
countries10.geojson https://raw.githubusercontent.com/nvkelso/natural-earth-vector/v5.1.2/geojson/ne_10m_admin_0_countries.geojson
houston.geojson   https://tigerweb.geo.census.gov/arcgis/rest/services/TIGERweb/Places_CouSub_ConCity_SubMCD/MapServer/4/query?where=GEOID%3D%274835000%27&outFields=GEOID%2CNAME&returnGeometry=true&outSR=4326&maxAllowableOffset=0.0005&geometryPrecision=5&f=geojson

GeoNames (CC BY 4.0), Natural Earth and the U.S. Census Bureau. See
docs/bridge_photo_places.md for the sources and scope of the data.
"""

import gzip
import json
import sys
from pathlib import Path
from zipfile import ZipFile

from shapely.geometry import mapping, shape


def polygons(code, geometry):
    coordinates = geometry["coordinates"]
    for polygon in coordinates if geometry["type"] == "MultiPolygon" else [coordinates]:
        rings = [[[round(x, 4), round(y, 4)] for x, y in ring] for ring in polygon]
        xs, ys = zip(*rings[0])
        yield [code, min(xs), min(ys), max(xs), max(ys), rings]


def build(folder):
    names = {}
    for line in (folder / "countryInfo.txt").read_text(encoding="utf-8").splitlines():
        if line and not line.startswith("#"):
            fields = line.split("\t")
            names[fields[0]] = fields[4]

    houston, = json.loads((folder / "houston.geojson").read_bytes())["features"]
    if houston["properties"]["GEOID"] != "4835000":
        raise ValueError("Expected Houston, Texas")
    boundaries = list(polygons("Houston", houston["geometry"]))
    for feature in json.loads((folder / "countries10.geojson").read_bytes())["features"]:
        code = feature["properties"]["ISO_A2_EH"]
        if code in names:
            # Simplify only national borders, keeping Houston's city limits intact.
            geometry = shape(feature["geometry"]).simplify(0.01)
            boundaries.extend(polygons(code, mapping(geometry)))

    cities = {}
    with ZipFile(folder / "cities15000.zip") as archive, archive.open("cities15000.txt") as rows:
        for row in rows:
            fields = row.decode().split("\t")
            name, lat, lon, kind, code = (fields[i] for i in (1, 4, 5, 7, 8))
            # Skip districts, neighborhoods, historical names and abandoned places.
            if kind in {"PPL", "PPLC", "PPLG"} or kind.startswith("PPLA"):
                cities.setdefault(code, []).append([name, float(lat), float(lon), int(fields[14])])

    data = {"countries": names, "boundaries": boundaries, "cities": cities}
    payload = json.dumps(data, separators=(",", ":"), ensure_ascii=False).encode()
    target = Path(__file__).resolve().parents[1] / "main/views_helpers/bridge_places.json.gz"
    target.write_bytes(gzip.compress(payload, mtime=0))


if __name__ == "__main__":
    build(Path(sys.argv[1]))
