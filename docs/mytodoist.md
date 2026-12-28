# My Todoist

Choose **My Todoist** in the
[app directory](private_access.md#app-directory) or open `/mytodoist/`.
Use the **Home** button at the top right to return. The Antibes password
protects the workspace and its edits. The Mac preview uses the project's
usual loopback-only access. [Django administration](private_access.md#django-administration)
provides a separate login for managing the same records. If a record changes
in another tab, review the latest version before saving again. Checking
**Completed** on a repeating task advances it to the next occurrence.

## Daily use

- **Today** starts grouped by project. Overdue tasks appear first. Click a
  task to edit it, its date to reschedule it, or its circle to complete it.
  Choose **Undo** to reverse a completion. **Display** can show completed
  tasks, change grouping and sorting, and narrow the list by priority or label.
- **Upcoming** includes the next seven days and any later days with tasks.
  Select a day to start there. **Today** resets the date strip.
- **Inbox** holds tasks without a project. Deleting a project moves its
  tasks to Inbox. Deleting a label keeps its tasks.
- **Filters & Labels** and the task editor's **Labels** picker list labels
  alphabetically, ignoring capitalization.
  Create a filter by combining project, label,
  priority, relative date and text. All selected conditions must match.
  Renaming a project or label preserves its saved filters. Update dependent
  filters before deleting the project or label.
- Click a project, label or saved filter icon in the page heading, **Favorites**
  or its list in **My Projects**, **Browse** or **Filters & Labels**.
  Search the 128 project icons by name or topic, such as `warehouse`, `travel`
  or `finance`. For labels and filters, the first option restores the original
  symbol. Choose from 24 colors below the grid. Each pick saves immediately.
  Click outside to close the picker.
- When adding or editing a project, label or filter, choose a color to preview
  the icons, then save the form. Label icons also appear next to task labels.
- Click a project, label or filter name in a list to open its tasks. Click the
  title at the top of the page to rename it. Press **Enter** or click away to
  save, or press **Escape** to cancel. Clearing the title keeps the original name.
- Use **…** on a project, filter or label to add it to Favorites or edit it.
- Select **Light**, **Dark** or **Follow Device** in the appearance menu at
  the top. Both pages remember your choice in this browser. Follow Device
  tracks changes to your system theme. It is the default for new installs.
- Press **Q** to add a task or **⌘ K** or **/** to search. Search includes
  descriptions and supports combinations such as `#work p1 @calls`.

## Phone layout

Use the bottom bar for **Today**, **Upcoming**, **Browse** and **Filters & Labels**
(shown as **Filters** on smaller phones). Browse contains Inbox, Favorites, My
Projects, Dashboard and the Antibes menu. **Search** and **+** share that bar.
Tap **+** to add a task, or a section's **+** to use its project, date or priority.
The bar stays available on phones in landscape, including during multi-select.
Tap a task to read its full title. Swipe right to complete,
swipe left to schedule, or hold a task to start selecting several tasks.

The top-right list button opens Display. A dot indicates a change from that
view's default settings. Under **…**, copy a link to the
current view or choose **Select tasks**. Tap the rows to select, then
schedule, move, set priority or complete the selection. If a selected task
has changed since the page loaded, the app leaves the whole group unchanged.
Copying a link doesn't grant access. A link to the loopback preview works
only on the Mac running it.

## Quick Add page

Open **Quick Add** from the sidebar or **Browse** on a phone, or pin **My
Todoist Quick Add** in the Antibes directory. Bookmark `/quick-add/` to open
the input directly. Older links to `/mytodoist/quick-add/` redirect there.
Quick Add uses the same private access and task list as My Todoist.
Tap **My Todoist** above the input to return to Today.

For a separate **+** icon, open `/quick-add/` in your phone's browser. Choose
**Add to Home Screen**, leave **Open as Web App** on if shown, and check that
the name is **Quick Add** before adding it. Unlock Antibes if prompted.
An icon installed under the old My Todoist identity still opens **Today**.
Keep your regular My Todoist icon and add the new shortcut separately.

You can set task reminders during review. Manage device notifications and
the task count badge in **My Todoist**. Quick Add has its own launch path
and does not register a notification worker or store tasks offline.

1. Type or dictate one task with your keyboard (up to 500 characters).
   Use the paperclip to choose pictures or documents, or take a photo on a
   supported phone. Pasting a screenshot also works.
2. Select **Fill with AI** or press Enter. Shift+Enter adds a line break.
   The [existing AI service](#fill-with-ai) receives the task text, local
   clock and project and label names. Files and filenames stay on the device.
3. Review the regular **Add task** form. Missing or unclear details use
   **Inbox**, **Priority 4** and **Today** in Houston time. Clear instructions
   override those defaults, including an explicit request for no date.
   **Undo fill** restores the original wording. If AI fails, try again or
   choose **Review manually**. With AI disabled the button reads **Review task**.
4. **Add task** saves the task with its attachments and clears the input for
   the next task. **Cancel** returns to your original text and attachments.
   Closing or reloading the page discards unsaved files.

## Pictures and files in a task

Click **Description** in a new or existing task and paste a screenshot with
**⌘ V**. On a Mac, **Control + Shift + Command + 4** copies a selected area to
the clipboard. **Add pictures** also accepts several files. On a phone,
choose **Add pictures** for the photo library or **Take photo** to request
the camera. The available choices depend on the device.

**Add files** accepts PDF, Word (.doc and .docx), Excel (.xls and .xlsx),
PowerPoint (.ppt and .pptx), and UTF-8 or UTF-16 text (.csv and .txt).
Tap a saved filename to download the original document. Documents keep their
contents and metadata. File type checks do not scan documents for malware.

Attachments appear below the text. Tap a picture to enlarge it, then tap again for
actual size. Use the arrows to browse or **×** in the viewer to close.
Use **×** on an attachment to remove it. **Save** or **Add task**
uploads new files and applies removals. If you change a task or its
attachments, **Cancel**, Escape and tapping outside the editor ask you to
confirm before discarding those changes.
The attachment count in a task row opens the editor.

**Completed one-time tasks keep their attachments for 30 full days.** The next
hourly check removes the live files and their links, keeping the task,
description, labels and completion status. This includes files added
after completion. Reopen the task before cleanup to keep the attachments.
Completing it again starts a fresh 30 days. Editing the text or changing
the due date does not restart the clock. Recurring tasks are excluded.
Existing [backup copies](database_backup.md#my-todoist-attachments) follow
their usual retention schedule.

Each task can hold ten attachments in total, up to 16 MB each and 32 MB of
new files per save. Use still PNG, JPEG or WebP images up to 50 megapixels. The app
applies the orientation, removes metadata and saves a PNG or JPEG copy up
to 4096 pixels on its longest side. Keep your originals for archival use.

Migration `0010_task_document_name` adds one nullable field to the existing
`0008_taskimage` table. Pictures keep their original links and a null document
name. Documents use random `.bin` storage names and a separate private download URL.
The files live in `/mnt/data/mytodoist_images/`, outside public media. Local
development uses the worktree's ignored `mytodoist_images/` directory.
Previews, larger pictures and downloads require the same private access as tasks.
Deleting a task removes its attachments after the database commit. See
[database backups](database_backup.md) for retention and recovery.

## Quick Add

Type `Check printer tomorrow at 3pm #work @calls p2` in a new task name.
If the project and label exist, the saved title is **Check printer**. The
other words set the date, time, project, label and priority.

- Type `#` for projects or `@` for labels. Choose an existing item with the
  mouse or use the arrow keys and Tab or Enter. Space accepts an exact
  name. You can use several labels. Plain project names stay in the title.
- The same shortcuts work when editing a task. For example, append `tomorrow p1`
  to the task name and choose **Save** to set tomorrow as the due date and
  Priority 1. Use `p1` through `p4` for priorities. Text already in the saved
  title stays literal. For a repeating task, changing the date moves the
  current occurrence and keeps the repeat schedule.
- To start a project, type a shortcut such as `#Renovation` and choose
  **Create project “Renovation”** with a click or Enter. Escape dismisses
  the suggestion and keeps an unknown hashtag in the title.
- Type a new label such as `@FollowUp` and choose **Create label “FollowUp”**
  with a click or Enter. This saves the label immediately and adds it to
  the draft alongside your other labels. Escape keeps an unknown `@word`
  in the title. For a name with spaces, use **Labels → New label**.
- For a name with spaces, open **Project** and type the full name in the
  search box. Choose **Create project** or use **New project** from the
  unfiltered list to pick a color, icon and favorite status. This also works
  when editing a task. Creating a project saves it immediately and selects
  it in the draft. Canceling the task leaves the new project in My Projects.
- Dates use Chicago time. Try `today`, `tomorrow`, `Friday`, `in 2 weeks`,
  `Jan 3`, `12/28` (month/day), or `2027-01-03`. A date without a year
  uses its next occurrence. Times include `9am`, `3:30pm` and `15:30`.
- Select the × on a recognized detail to keep those words in the title.
  Changing a field manually replaces the corresponding shortcut.
  Descriptions are never parsed.

### Fill with AI

In **Add task**, use keyboard dictation or type one sentence in **Task name**.
For example, “Call Ana tomorrow at nine in the morning about the shipment.
Put it in Work and tag it Calls.” Choose **Fill with AI**. Review the title,
description, project, labels, priority and schedule, then choose **Add task**.
**Undo fill** restores the original wording and fields until you edit the draft.
The regular task editor uses AI only when you select **Fill with AI** for a new task.

Missing details keep the usual Quick Add defaults. For example, starting from
Today sets today's date and starting from a project selects that project.
Relative dates use Chicago time. When you name a project or label, the AI
prefers an exact name and can recognize variations such as “errand” for
**Errands** or “summer vacation” for **Summer Trip**. Check the highlighted
message if a match is unclear. Only existing projects and labels can be
selected. Set reminders and repeats with the usual controls. A due time
alone doesn't trigger a notification.

Each **Fill with AI** request sends the task name, local clock information
and all existing project and label names to OpenAI through the shared Antibes
client. My Todoist doesn't record audio or send other tasks, attachments or the
separate description field. If the request fails, the draft stays editable.

The feature defaults to off. Set `MYTODOIST_AI_ENABLED=True` in the private
environment to enable it. Use the same [OpenAI key file](myfinance.md#data-and-configuration)
as MyFinance. The two apps have independent switches and request limits.
No additional service or migration is required.

## Reminders

Type `!` after a space in a new or existing task name. Pick a suggestion
with the mouse, arrow keys and Enter, or type the whole shortcut. **Pick a
date and time** opens the custom picker. Choose **Add reminder** there, then
save the task. Click the bell on a task to review or remove reminders.

| Try | Reminder |
| --- | --- |
| `!30m`, `!2h30m` | Count from when you save |
| `!3pm`, `!tomorrow`, `!Fri 9am` | Next 3 PM, tomorrow at 9 AM, or Friday at 9 AM |
| `!later` | Four hours from now, rounded down to the hour |
| `!0mb`, `!15mb`, `!1h before` | At the task time or 15 minutes or one hour before it |
| `!every day 9am`, `!every Sat 3pm`, `!every 2 hours` | Repeat independently of the task schedule |

Combine reminders with other shortcuts, for example
`Call supplier tomorrow at 3pm !30mb !tomorrow 9am p1`. Times use Chicago time.
A reminder before a timed task follows its date and repeat schedule. If you
remove the task time, that saved reminder pauses until you set a time again.
Adding a new `!30mb` to an untimed task counts 30 minutes from now.

### App icon and task count

Launch **My Todoist** from the Midnight M icon to open **Today**. The icon
badge counts unfinished tasks due today or earlier across all projects and
Inbox. It follows Chicago dates, ignores display filters and disappears at
zero. Open **Notifications** for a preview with your current count.

On iPhone, allow notifications for the Home Screen app and leave badges
enabled. Completing a task updates the badge on that device as soon as the
save succeeds. The installed app checks for changes on other devices every
10 seconds while visible, including at midnight in Chicago. Regular tabs
check every 30 seconds. A sleeping browser can delay a check. Returning to
the app refreshes the count.

With the app closed, iPhone updates the count when a daily summary, reminder
or test notification arrives, or when you reopen the app. An installed Chrome app
with notifications enabled can also refresh quietly when Chrome allows
background sync. The browser chooses the timing. Midnight, task completions
and changes to the count never generate extra alerts.

### Notifications when My Todoist is closed

Use the HTTPS site in an up-to-date browser. Enable notifications separately
on each device where you want reminders.

1. **iPhone** — Open My Todoist in Safari. Tap **Share → Add to Home Screen**,
   leave **Open as Web App** enabled if shown, then tap **Add**. Launch My Todoist
   from its icon and unlock Antibes if prompted.
2. **Mac** — In Safari on macOS Sonoma or later, choose **File → Add to Dock**
   and open the new app. You can also use a supported browser directly.
   Enroll just the one you use to avoid two copies on the same Mac.
3. In My Todoist, open **… → Notifications** on the phone or **Antibes menu →
   Notifications** on the Mac. The same setting is available under
   **Reminders → Notifications on this device** when editing a task.
4. Choose **Enable notifications**, allow the system prompt, then **Send test
   notification**. To check scheduling, save a sample task with `!2m`, close
   the app and wait for the alert. Tap it to open that task.

You receive enabled daily summaries, the reminders you set and any tests
you request. A due date alone does not schedule an individual alert. Tap a
reminder to open the task. Task titles may appear on the Lock Screen.
**Turn off** stops alerts for this
installation. **Lock this browser** also removes its server registration. An
alert already sent can still arrive. Check device notification settings and
Focus if a test is accepted but you don't see it.

The [server scheduler](web_push.md) checks every 20 seconds. Delivery depends
on connectivity and the device. The open page also checks every 30 seconds
and when you return, even if push is off. Dismiss a card to clear that
occurrence. Closing a system notification leaves the card available. Missed
repeating reminders show the most recent occurrence when you return.
Opening tasks and saving edits require a connection.

### Daily summaries

Open **Notifications → Daily summaries** to change the morning, midday and
evening times or turn any of them off. Choose **Save schedule** to apply the
changes to every device with My Todoist notifications enabled. To silence
summaries everywhere and keep your individual reminders, turn off all three
switches and save.

The three defaults are **7 AM, noon and 5 PM Houston time**, every day
including weekends. They stay on Houston time while you travel. A summary
uses the same count as the badge, including tasks due later today. It skips
zero and never includes task titles. For example, you might receive
**My Todoist** with the message “12 tasks due today or overdue”. Tap the
summary to open **Today**.

Choose different times for enabled summaries. If a summary has already run
today, including a skipped zero count, changing its time takes effect the
following day. Reopen Notifications to see changes saved on another device.

## Scheduling and repeats

Choose **Today**, **Tomorrow**, **This weekend**, **Next Monday**, **In one
week** or a date on the calendar. This weekend means Saturday, or today
if it is already Saturday or Sunday. Next Monday always means a later day.
**No date** clears the date, time and repeat schedule. The same shortcuts
work in Quick Add and when scheduling multiple tasks.

Try `Review inventory every Monday at 8am #work p1`. The Repeat field also
accepts `every day`, `every weekday`, `every Monday and Thursday`,
`every week`, `every 2 weeks`, `every month`, `every month on the 15th` and
`every year`. Clear Repeat to keep a single dated task.

Completing a recurring task advances that task to the next occurrence
after both today and its due date. Missed occurrences are skipped.
Rescheduling changes only the current occurrence. The original cadence
survives short months and leap years. Undo restores the previous due date
unless the task has changed since completion.

## Dashboard and refresh

Open **Shortcuts → My Todoist Dashboard** in the directory or choose **Dashboard**
from the sidebar or **Browse** in My Todoist. The dashboard shows
open tasks for today and the next nine days. Select a total or cell to open
the matching list by date, project and priority. Overdue and unscheduled
tasks are separate. **Pull old tasks to today** moves all open overdue
tasks to today after confirmation, preserving times and repeat schedules.

Reloading the page reads SQLite. Returning to a tab or a restored page
also reads fresh data from Django. A draft or a multi-selection defers the
refresh until it is closed. A stale edit is rejected instead of overwriting
a newer change. When the badge count differs from the loaded list, the app
refreshes that list once it is safe to do so. The visible dashboard also
refreshes every five minutes.

## App updates

My Todoist checks for new app files on launch, when you return to the app,
when the connection comes back and when you open the Antibes menu. On a
phone, go to **Browse → Antibes menu**. On a tablet or computer, select
**DIEGO** in the sidebar. **Last deployed** shows when the web release
loaded on this device passed verification, in Houston time (CST or CDT).
If an update is waiting, the displayed time stays with the open version
until you update. **Check for updates** compares the app files to the server.
A green **You’re up to date** means the two versions matched on the last check.

Choose **Update now** to reload the current view. The app checks again
before reloading and waits for you to finish any edits or task selections.
**Later** hides the notice for that version on the open page. You can still
update through the Antibes menu. No reinstall is needed.

The version covers the workspace, Quick Add and dashboard templates, scripts, styles
and notification worker. Editing tasks or deploying another Antibes app
doesn't change it. The private version check returns no task data.

P1 [verifies a new web commit automatically](recovery.md#automatic-deployment-time)
and saves its Houston deployment time even for a manual release. A web
release that keeps the same My Todoist files updates the time without
prompting you to reload. A routine restart preserves the time. If the
open version has no matching verified release yet, it shows **Not recorded**.

## Data and release notes

The workspace, Quick Add and dashboard share projects, tasks, labels,
filters, reminders and attachment references in
SQLite. [Pictures and documents](#pictures-and-files-in-a-task) live outside the database.
The browser remembers display and alert preferences. No page requires
Todoist or a Todoist API token. There is no ongoing sync.

Each local worktree starts with an empty, ignored `db.sqlite3`. Preserve any
needed records and their matching attachments before removing the worktree.
Keep private fixtures out of Git. Do not replace the destination's whole database.

Migration `0006_label_filter_icons` adds an icon field to labels and saved
filters. SQLite rebuilds both tables, copying existing rows with their
original symbols. The migration keeps task links and filter conditions.
Preview data stays local.

Migration `0007_daily_summaries` creates the shared schedule and inserts
three enabled times. Follow the [Web Push instructions](web_push.md#daily-summaries)
for the separate reminder process.

Migration `0009_task_completed_at` adds a nullable completion timestamp.
Previously completed tasks with no recorded time are skipped. After the
approved release, check `python manage.py cleanup_task_pictures --dry-run`
on P1 with the production environment active and inherited `SQLITE_PATH`
unset. Review and install [the cleanup service](../ops/systemd/antibes-task-pictures.service)
and [its timer](../ops/systemd/antibes-task-pictures.timer) under
`/etc/systemd/system/`. Run `sudo systemctl daemon-reload`, then
`sudo systemctl enable --now antibes-task-pictures.timer`. Check
`systemctl list-timers --all antibes-task-pictures.timer` and
`journalctl -u antibes-task-pictures.service`. The timer runs 15 minutes
past each hour and catches up after downtime. If a file removal fails, a
private marker lets the next run retry it after checking for a live link.
The existing cleanup command and timer include documents in their picture counts.

From the worktree root, run the local tests with

```sh
source .venv/bin/activate
unset SQLITE_PATH
python manage.py test
node --experimental-default-type=module --test tests/mytodoist*.test.mjs
```

For the extra mobile layout check, use a local development server with
loopback access and a Node environment with Playwright and its browser
installed. Set the port to the one used by the preview. The test supplies
fictional tasks in the browser and blocks writes.

```sh
MYTODOIST_TEST_PORT=8000 node --experimental-default-type=module --test tests/mytodoist_mobile.test.mjs
MYTODOIST_TEST_PORT=8000 MYTODOIST_TEST_BROWSER=webkit node --experimental-default-type=module --test tests/mytodoist_mobile.test.mjs
```
