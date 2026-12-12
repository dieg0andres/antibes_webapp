# Bridge dashboard

Open [/bridge/](http://127.0.0.1:8000/bridge/) on the development server.
The page uses the existing personal finance spreadsheet ID and service account.
It requests read-only Sheets access and needs no database migrations.

The dashboard matches the current Chicago month in Bridge column A and divides
the balance in B by 1,000. It matches the current year in Retirement column A
and uses column I directly because it is already in thousands. All calculations
use the underlying numbers before rounding for display.

The header shows Houston time in 24-hour format and the temperature in °F.
The display checks the Mortgage weather cache every 30 minutes, using the
same Houston feed if the cache is empty. This reuses the daily account data.

## Daily refresh

An open display refreshes at midnight in America/Chicago. The first request
of the day also works after sleep or downtime. The display and the Django
command share one daily result in the file cache. A blank amount stays blank.
After a Sheets error, the page retries in 15 minutes and labels any retained
reading with its date. It never reuses a previous month's balance.

For unattended refreshes with no browser open, schedule the following in
the project user's crontab on a host using Chicago local time. This example
uses the Pi project path. The command reads the project's existing .env.

```cron
0 0 * * * cd "$HOME/my_stuff/01_Projects/antibes_webapp" && .venv/bin/python manage.py update_bridge >> logs/update_bridge.log 2>&1
```

Before exposing this route through a tunnel, restrict access to the intended
display and viewers. The view itself does not require a Django login.
