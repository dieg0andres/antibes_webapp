# Enhanced Bridge

Both household displays open [the live dashboard](https://app.antibesln.com/bridge/enhanced/)
on desktop login. See [kiosk setup and recovery](kiosk.md) for the dedicated
Chromium profiles, startup retries, maintenance and repair. The [Mac mini
tunnel](macmini-recovery.md) and [P1 web service](recovery.md) must both be
available. Pair each phone once with each new display profile. A phone
connected to a previous window can still control that older window.

Open [Enhanced Bridge](http://127.0.0.1:8000/bridge/enhanced/) on the Mac running Django.
New Mac worktrees created with `./tools/task` set `DJANGO_DEBUG=True` in their
ignored `.env`. Use the same setting in existing Mac checkouts for local previews
on `127.0.0.1`, `localhost` or `[::1]`. Bind the development server to loopback.

On the Pi, leave `DJANGO_DEBUG` unset or set it to `False`. Django accepts
`app.antibesln.com` and any exact hostname configured in `BRIDGE_DISPLAY_HOST`.
Use a bare hostname without a scheme, port or wildcard. The Pi uses
`BRIDGE_DISPLAY_HOST=app.antibesln.com`, which enables the dashboard, balances,
watchlist and photo previews there without a login.

The dashboard opens on the balance and annual plan.
It embeds that screen from `/bridge/enhanced/balance/` on the same origin.

Tap either side of the screen to switch features. Tap near the top center for
the previous view and the bottom center for the next. The four arrow keys do the
same thing. The arrows fade after a few seconds and the touch areas stay active.
Tap the center once to see the arrows again without changing the view.
The display remembers the selected view of each feature while the page is open.

To run the optional phone layout test with Playwright, use the port of a local
development server. The test substitutes fictional data for all display feeds
and blocks remote writes. Set `BRIDGE_TEST_BROWSER=webkit` for WebKit.

```sh
BRIDGE_TEST_PORT=8000 node --experimental-default-type=module --test tests/bridge_mobile.test.mjs
```

## Share Bridge displays with multiple remotes

Use the same Bridge Enhanced server for every display and phone. Keep using
the same browser profile on each device. Refresh the phone and display pages
after the upgrade. Existing pairings retain their credentials, display names,
IDs and expiry dates. Leave them paired.

### Add a phone or display

1. On the display, hold the center for three seconds with a finger or mouse.
   If **Manage remotes** opens, choose **Pair another remote**. A new display
   shows a code immediately.
2. On the phone, open [Bridge Remote](https://app.antibesln.com/bridge/enhanced/remote/control/).
   Tap **Add display** if already paired. On a new phone, enter an identifying
   name such as *Diego’s phone*.
3. Enter the six-digit code and tap **Pair**. A code works once for two minutes.
   You can name a new display here. An existing display keeps its shared name.
   Closing the invitation or letting it expire leaves existing remotes connected.
4. Repeat for each phone and display that should be connected. Pairing with one
   display grants no access to other displays.

Tap **Nightstand** or **Master Room TV** above the arrows. Three or more displays
use a picker. Each phone remembers its own selection when browser storage is
available. Left and right switch features. Up and down switch views. Taps go to
the display selected when you pressed the arrow. Two phones can use the same
display, which processes their commands in the order the server accepts them.

### Names and access

- Tap **This remote** below the arrows to rename your phone on all its displays.
  Existing phones get a starting name such as *Remote 1*.
- Select a display and tap **Edit display** → **Save name** to rename that
  display for everyone. Names can have up to 32 characters. Use distinct
  names for remotes on the same display and displays on the same phone.
- To remove a display from this phone, use **Edit display** → **Remove display**
  → **Confirm removal**. Other phones stay connected.
- To revoke a phone from a display, hold the display center, choose **Disconnect**
  next to that phone, then **Confirm disconnect**. For a lost phone, repeat
  on each display it could control. Reconnecting requires a new code.

Use one dashboard tab per paired display browser. Each pairing lasts up to a
year and survives midnight reloads and Django restarts. Clearing cookies or
closing a private browser session can require pairing again. Keep the existing
Django secret key and private `data_store/bridge_remote/` directory on releases.
The first pairing or polling request upgrades older records in the locked JSON
file. A rollback to the previous release would also require the previous file
format, so retain a private copy for rollback. No database migration is needed.

Each display checks for taps once a second, then every 250 ms for 15 seconds
after receiving a tap. Commands expire after five seconds. The highlight
identifies the selected display. It does not confirm that the screen is awake.
The phone receives no copy of the screen.

### Test two phones and two displays locally

Open [Nightstand](http://localhost:8000/bridge/enhanced/#clock),
[Master Room TV](http://127.0.0.1:8000/bridge/enhanced/#calendar),
[phone A](http://127.0.0.1:8000/bridge/enhanced/remote/control/) and
[phone B](http://localhost:8000/bridge/enhanced/remote/control/) in separate
Mac tabs using the development server’s port. The two hostnames isolate the
two sets of cookies. Each hostname uses separate cookies for the display and
the remote. Pair each phone with both displays, switch their targets, try
both phones on one display and reload. Disconnect phone B from the TV and
confirm the other three connections still work.

## Features

| Feature | Available views |
| --- | --- |
| [Bridge](http://127.0.0.1:8000/bridge/enhanced/#bridge) | Current balance, annual plan and progress, Houston time and temperature |
| [Photos](http://127.0.0.1:8000/bridge/enhanced/#photos) | One shuffled photo per minute, with hourly memories on matching dates |
| [Clock](http://127.0.0.1:8000/bridge/enhanced/#clock) | 21 faces, including analog, digital, illustrated and word clocks |
| [World Clocks](http://127.0.0.1:8000/bridge/enhanced/#world) | Digital with landmarks, analog dials, time differences from Houston |
| [Calendar](http://127.0.0.1:8000/bridge/enhanced/#calendar) | Month, today, three months, this week and next, year in dots |
| [Weather](http://127.0.0.1:8000/bridge/enhanced/#weather) | Houston now, the next two or three days, the upcoming weekend when separate |
| [Stocks](http://127.0.0.1:8000/bridge/enhanced/#stocks) | One ticker every three minutes, in alphabetical order |
| [At a Glance](http://127.0.0.1:8000/bridge/enhanced/glance/) | Balance, Houston time, day and date, and current Houston weather |

## At a Glance

Go left once from Balance or open [At a Glance](http://127.0.0.1:8000/bridge/enhanced/#glance).
Use Up and Down on the display, keyboard or phone remote to cycle through twelve
layouts. The selected layout stays on screen. You can bookmark it directly.

- [Nightstand](http://127.0.0.1:8000/bridge/enhanced/#glance/nightstand) has a large clock on a dark background.
- [Paper](http://127.0.0.1:8000/bridge/enhanced/#glance/paper) highlights the weekday on a light background.
- [Skyline](http://127.0.0.1:8000/bridge/enhanced/#glance/skyline) shows the clock and weather above downtown Houston.
- [Statement](http://127.0.0.1:8000/bridge/enhanced/#glance/statement) puts the balance in the center.
- [Bare](http://127.0.0.1:8000/bridge/enhanced/#glance/bare) uses four lines of white text on black.
- [Volt](http://127.0.0.1:8000/bridge/enhanced/#glance/volt) splits the screen diagonally between black and lime.
- [Tide](http://127.0.0.1:8000/bridge/enhanced/#glance/tide) places a sailboat and waves between the readings.
- [Orbit](http://127.0.0.1:8000/bridge/enhanced/#glance/orbit) surrounds the digital clock with an orange hour marker and a blue minute marker.
- [Cobalt](http://127.0.0.1:8000/bridge/enhanced/#glance/cobalt) puts the weekday in large white type on blue.
- [Blocks](http://127.0.0.1:8000/bridge/enhanced/#glance/blocks) gives each reading its own solid color.
- [Arcade](http://127.0.0.1:8000/bridge/enhanced/#glance/arcade) uses an amber seven-segment clock.
- [Bloom](http://127.0.0.1:8000/bridge/enhanced/#glance/bloom) frames the readings with flowers.

All layouts use the same dollar amount in thousands as Balance. The time uses
the 24-hour Houston clock. Weather shows the current temperature in °F and
conditions from the Weather screen with today's forecast high and low.
An older balance shows its date. An older weather reading shows its update
time and disappears after two hours or at Houston midnight, whichever comes first.

## Daily updates

At midnight Houston time (`America/Chicago`), the enhanced tab reloads the
whole page and checks the photo folder and watchlist, whichever feature is on
screen. If the display sleeps through midnight, it catches up when it wakes.
If the dashboard is unreachable, the tab keeps running and retries every minute.
The browser does this on its own while the tab is open.

The URL keeps the current feature. The tab uses temporary session storage to
restore its views, including the current ticker if still available. Photos
resume from the saved shuffle after any new anniversary group. A reload or
manual change restarts the one-minute photo timer or three-minute stock timer.
Updated scripts and styles get new URLs automatically on the next page load.
An older tab that predates automatic refresh needs one manual reload to start.

## Balance and plan

Bridge uses the workbook identified by `PERSONAL_FINANCE_SPREADSHEET_ID` and
the read-only service account. Keep the Bridge and Retirement tabs available.
The watchlist uses Bridge column G. The balance screen finds the current
Houston month in Bridge column A and divides the
balance in column B by 1,000. It finds the current year in Retirement column A
and reads the planned brokerage contribution from column G, already in
thousands. It calculates progress before rounding the amounts for display.

The first request each Houston day refreshes the shared file cache. If Sheets
is unavailable, the screen retries after 15 minutes. It dates any retained
reading and never shows a previous month's balance as current. The header
shows 24-hour Houston time and checks the OpenWeather cache every 30 minutes.
It fetches the temperature directly if the cache is empty.

To refresh the same cache even when the display is off, the optional
`update_bridge` command can run at midnight on a host set to Chicago time.

```cron
0 0 * * * cd "$HOME/my_stuff/01_Projects/antibes_webapp" && .venv/bin/python manage.py update_bridge >> logs/update_bridge.log 2>&1
```

## World Clocks

Tap right from Clock to compare Houston, Brussels, Bengaluru and Singapore.
The digital view uses 24-hour time. The analog view and the comparison list
use AM and PM. In the list, Home means Houston and the offsets show how far
each city is ahead. The browser applies each city's time zone rules, including
the weeks when US and European daylight saving dates differ.

The sun and light dials indicate 6 AM to 6 PM in each city. The moon and dark
dials cover the other hours. These are fixed local times, independent of sunrise
and sunset.

## Photos

Drop JPG, PNG, WebP or GIF files up to 50 megapixels directly into
`bridge_photos/` at the project root. The display uses the first frame of
animated images. Export HEIC images as JPEG first.
The folder is excluded from Git. The display reads the folder once per
Houston day per server process. Additions appear on the next daily scan.
Removed files are skipped. The display respects photo orientation and fits
the entire picture on screen. Only images from this folder appear.

Each photo stays on screen for one minute. The daily scan compares the
original camera date (EXIF `DateTimeOriginal`) with Houston's month and day.
Photos from earlier years on that date appear oldest first when you open
Photos, with [anniversary and location captions](bridge_photo_places.md).
The group repeats at the first slide change after an hour. A group that
fills an hour finishes before the next group starts, with a regular slide
in between if available.

The regular rotation shuffles every other photo, including undated ones.
It shows each once before reshuffling and avoids an immediate repeat when
there are at least two regular photos. The hourly group pauses this order.
Up revisits earlier slides and Down moves forward again. Both restart the
one-minute timer. Other features stay on screen until you return to Photos.

Each display browser saves its shuffled photo URLs and next position locally.
After a midnight refresh or browser restart, the regular rotation continues
with the next unseen photo. The scan drops removed files and mixes new photos
into the unplayed part of the order. Clearing site data or changing browser
profiles starts a new shuffle. If local storage is disabled, the shuffle
still works while the page is open.

The server keeps at most four compressed previews per process in memory, each
at most 1600 × 960 pixels. It strips metadata from the previews and leaves
the originals untouched. On the Pi, `BRIDGE_PHOTO_DIR` points to
`/mnt/data/bridge_photos` on the external disk, outside the web server's
static and media directories. Check that `/mnt/data` is mounted before
copying new files over SSH. The midnight check reads the Pi's folder.
It does not transfer files from the Mac.

## Weather

The forecast uses [Open-Meteo](https://open-meteo.com/en/docs) for Houston
77082 and refreshes every 15 minutes while visible. The balance screen
uses OpenWeather, so temperatures can differ.
The precipitation percentage is the highest forecast chance for that day.
On Wednesday the short forecast ends on Friday. Thursday through Saturday
the weekend is already covered by today and the short forecast. On Sunday
the weekend view looks ahead to the following Saturday and Sunday.

## Stocks

Use one Yahoo Finance symbol per row in `Bridge!G2:G` in **Financial Plan 2025**.
The dashboard uses the existing read-only Sheets connection. It skips blanks,
duplicates, malformed entries and tickers the provider cannot find. It ignores
the leading `^` on index symbols when sorting. Examples include `AAPL`, `SPY`
and `^GSPC`. If the sheet read fails, the display retains the last list and
retries in 15 minutes.

[Yahoo Finance](https://finance.yahoo.com/) price histories are cached for
an hour. Each view shows the closing price and date of the most recent
completed session available. A same-day bar is eligible 15 minutes after
the exchange's regular close. The chart covers up to one year. For readability
the display rounds prices and percentage changes to whole numbers, with one
decimal place for changes smaller than 1% in either direction. Rounding the
displayed price has no effect on the return calculations.

| Label | Comparison |
| --- | --- |
| Last session | Last completed close versus the previous close |
| 5 sessions | Last close versus five trading sessions earlier |
| 20 sessions | Last close versus 20 trading sessions earlier |
| YTD | Last close versus the previous year-end |
| Prior year, shown by year number | That calendar year's start-to-end return using year-end closes |
| Annualized return | Compound annual growth over 1, 3, 5 and 10 years |
| Total return | Cumulative change over 5 and 10 years |

For non-trading dates, the calculation uses the previous available close
within seven days. Session counts use completed trading days. Missing periods
are hidden. Returns use [adjusted closes](https://help.yahoo.com/kb/SLN28256.html)
when available throughout the history. Indices and incomplete adjusted
series use price returns, with the cumulative row labeled **Price change**.
