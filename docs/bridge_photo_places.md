# Enhanced Bridge photo captions

An anniversary outside Houston can read “7 years ago today · Paris, France”.
On a narrow photo, the place moves to its own line. The date stays on its
own for Houston and for pictures without usable GPS. Photos in the regular
rotation have no caption.

The server checks the original camera date first. For a matching anniversary
it reads the EXIF latitude, longitude and compass directions locally.
Only the display name is added to that memory in the photo list. The browser
receives no coordinates or filenames, and the JPEG previews still have their
metadata removed. Anyone who can view the dashboard can see that day's labels.

## How the place is chosen

The Houston city boundary determines which photos stay date-only. Nearby
towns outside the boundary can appear. Elsewhere, Bridge looks for a city
center within 15 km in the mapped country. Within 6 km of a city of at
least a million people, it prefers that city over a smaller district. When
no city is close enough, the caption uses the country alone. City-states
such as Singapore get a single label.

The map is approximate, particularly around borders, suburbs and coastlines.
A point just offshore can still match a nearby city. If neither the country
nor a nearby city is known, Bridge keeps the anniversary without a place.

## Local data

The private, Git-ignored `data_store/bridge_places/` cache holds individual
display labels keyed by the existing photo ID. Replacing a file changes its ID.
The daily scan can reuse a cached label after a restart. A cache miss needs
no internet connection or API key.

The bundled `main/views_helpers/bridge_places.json.gz` contains only public
map data. Its sources are [GeoNames](https://www.geonames.org/export/)
city and country records under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/),
[Natural Earth](https://www.naturalearthdata.com/downloads/10m-cultural-vectors/10m-admin-0-countries/)
country outlines and the [U.S. Census Bureau TIGERweb](https://tigerweb.geo.census.gov/arcgis/rest/services/TIGERweb/Places_CouSub_ConCity_SubMCD/MapServer/4)
Houston city boundary (GEOID 4835000). The build filters the city records,
simplifies country shapes, rounds boundary coordinates and adds bounding boxes.

The app needs no extra runtime packages or database migration. To refresh
the map, use a separate build environment with Shapely 2.1.2 and the four
public inputs listed in [the build script](../tools/build_bridge_places.py).
Run `python tools/build_bridge_places.py /path/to/downloads` and refresh the
place cache when changing the data or matching rules.
