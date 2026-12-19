import {dateChoices, dayInZone, monday, offset} from "./tasks.js";
import {durationAt, reminderClock, reminderLabel, reminderValue} from "./reminders.js";

const months = ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"];
const dayNames = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"];
const weekdays = dayNames.map(name => name.slice(0, 3).toLowerCase());
const monthName = "jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?";
const monthFirst = new RegExp(`^(${monthName})\\.?\\s+(\\d{1,2})(?:st|nd|rd|th)?(?:,?\\s+(\\d{4}))?`, "i");
const dayFirst = new RegExp(`^(\\d{1,2})(?:st|nd|rd|th)?\\s+(${monthName})\\.?(?:,?\\s+(\\d{4}))?`, "i");
const weekday = /^(?:(next|this)\s+)?(mon(?:day)?|tue(?:s(?:day)?)?|wed(?:nesday)?|thu(?:rs(?:day)?)?|fri(?:day)?|sat(?:urday)?|sun(?:day)?)/i;
const relativeDays = {today: 0, tod: 0, tomorrow: 1, tom: 1, tmr: 1, "day after tomorrow": 2, yesterday: -1, "next week": 7};
const pad = n => String(n).padStart(2, "0");
const endsWord = (text, end) => /^[,;.!?)]*(?:\s|$)/.test(text.slice(end));

// Resolve an omitted year to the next occurrence. Check the components again
// because JavaScript normalizes impossible dates such as February 30.
function calendarDay(year, month, day, today) {
    const first = year ? Number(year) : Number(today.slice(0, 4));
    for (let y = first; y <= Math.min(9999, first + (year ? 0 : 8)); y++) {
        const value = `${y}-${pad(month)}-${pad(day)}`;
        if (y < 1000 || (!year && value < today)) continue;
        const date = new Date(value + "T00:00:00Z");
        if (Number.isFinite(date.getTime()) && date.toISOString().startsWith(value)) return value;
    }
    return null;
}

function dateAt(text, today) {
    const prefix = text.match(/^on\s+/i)?.[0] || "";
    const rest = text.slice(prefix.length);
    let match, value;
    if ((match = rest.match(/^(this weekend|in one week|no date)/i))) {
        const [label, day] = Object.entries(dateChoices(today)).find(([label]) => label.toLowerCase() === match[0].toLowerCase());
        return {field: "due", value: day, length: prefix.length + label.length};
    }
    if ((match = rest.match(/^(day after tomorrow|today|tomorrow|yesterday|next week|tod|tom|tmr)/i))) {
        value = offset(today, relativeDays[match[0].toLowerCase()]);
    } else if ((match = rest.match(/^in\s+(\d{1,3})\s+(days?|weeks?)/i))) {
        value = offset(today, Number(match[1]) * (/^w/i.test(match[2]) ? 7 : 1));
    } else if ((match = rest.match(weekday))) {
        const target = weekdays.indexOf(match[2].slice(0, 3).toLowerCase());
        value = offset(monday(today), target);
        if (match[1]?.toLowerCase() === "next" || value < today) value = offset(value, 7);
    } else if ((match = rest.match(/^(\d{4})-(\d{1,2})-(\d{1,2})/))) {
        value = calendarDay(match[1], match[2], match[3], today);
    } else if ((match = rest.match(/^(\d{1,2})\/(\d{1,2})(?:\/(\d{4}|\d{2}))?/)) ||
               (match = rest.match(/^(\d{1,2})-(\d{1,2})-(\d{4})/))) {
        const year = match[3]?.length === 2 ? "20" + match[3] : match[3];
        value = calendarDay(year, match[1], match[2], today);
    } else if ((match = rest.match(monthFirst))) {
        value = calendarDay(match[3], months.indexOf(match[1].slice(0, 3).toLowerCase()) + 1, match[2], today);
    } else if ((match = rest.match(dayFirst))) {
        value = calendarDay(match[3], months.indexOf(match[2].slice(0, 3).toLowerCase()) + 1, match[1], today);
    }
    if (value) return {field: "due", value, length: prefix.length + match[0].length};
}

const dayName = "(?:" + dayNames.join("|") + ")";
const repeatDays = new RegExp(`^every ${dayName}(?:(?:, *(?:and )?| and )${dayName})*`, "i");

function repeatAt(text) {
    const match = text.match(repeatDays) ||
        text.match(/^every (?:day|weekday|week|[1-9]\d? weeks?|month(?: on (?:the )?(?:3[01]|[12]\d|[1-9])(?:st|nd|rd|th)?)?|year)\b/i);
    if (!match || /^every month on\b/i.test(text) && match[0].toLowerCase() === "every month") return;
    return {field: "recurrence", value: match[0], length: match[0].length};
}

// Preview the first date. Django validates the rule and advances later occurrences.
export function firstDue(rule, start) {
    if (/^every weekday$/i.test(rule)) {
        return start > offset(monday(start), 4) ? offset(monday(start), 7) : start;
    }
    if (repeatDays.test(rule)) {
        const days = rule.toLowerCase().match(new RegExp(dayName, "gi"));
        return days.map(name => {
            const day = offset(monday(start), weekdays.indexOf(name.slice(0, 3)));
            return day < start ? offset(day, 7) : day;
        }).sort()[0];
    }
    const month = rule.match(/^every month on (?:the )?(\d{1,2})/i);
    if (month) {
        const date = new Date(start);
        const candidate = delta => {
            const last = new Date(Date.UTC(date.getUTCFullYear(), date.getUTCMonth() + delta + 1, 0));
            last.setUTCDate(Math.min(last.getUTCDate(), Number(month[1])));
            return last.toISOString().slice(0, 10);
        };
        return candidate(0) < start ? candidate(1) : candidate(0);
    }
    return start;
}

function timeAt(text) {
    const match = text.match(/^(at\s+)?(?:(noon|midnight)|(\d{1,2})(?::(\d{2}))?(?:\s*(am|pm))?)/i);
    if (!match) return;
    const [, at, word, hour, minute, period] = match;
    if (!word && !at && !period && !minute) return;
    let h = word ? (word.toLowerCase() === "noon" ? 12 : 0) : Number(hour);
    if (period) {
        if (h < 1 || h > 12) return;
        h = h % 12 + (period.toLowerCase() === "pm" ? 12 : 0);
    }
    if (h > 23 || Number(minute) > 59) return;
    return {field: "time", value: pad(h) + ":" + (minute || "00"), length: match[0].length};
}

function recurringReminder(text) {
    const interval = durationAt(text.slice(6));
    if (interval?.value.after) return {value: {interval: interval.value.after}, length: 6 + interval.length};
    const rule = repeatAt(text);
    const shortDay = text.match(/^every (mon|tue|wed|thu|fri|sat|sun)\b/i);
    const prefix = rule?.length ?? shortDay?.[0].length ?? 5;
    const start = prefix + text.slice(prefix).match(/^\s*/)[0].length;
    const clock = start > prefix && timeAt(text.slice(start));
    if (!clock && !rule && !shortDay) return;
    const day = shortDay && dayNames[weekdays.indexOf(shortDay[1].toLowerCase())];
    const every = rule?.value ?? (day ? "every " + day : "every day");
    return {value: {every, time: clock ? clock.value : "09:00"}, length: clock ? start + clock.length : prefix};
}

// Consume the entire reminder before the ordinary date/time parser runs.
// An unqualified time means its next occurrence in the workspace time zone.
function reminderAt(text, today, now) {
    if (/^every /i.test(text)) return recurringReminder(text);
    const duration = durationAt(text);
    if (duration) return duration;
    if (/^later\b/i.test(text)) {
        const hour = Number(now.slice(0, 2)) + 4;
        return {value: {at: offset(today, Math.floor(hour / 24)) + "T" + pad(hour % 24) + ":00"}, length: 5};
    }
    const date = dateAt(text, today);
    if (date && (!date.value || !endsWord(text, date.length))) return;
    const start = date ? date.length + text.slice(date.length).match(/^\s*/)[0].length : 0;
    const clock = timeAt(text.slice(start));
    if (!date && !clock) return;
    const day = date?.value ?? (clock.value > now ? today : offset(today, 1));
    const at = day + "T" + (clock?.value ?? "09:00");
    return {value: {at}, length: clock ? start + clock.length : date.length};
}

export const inboxProject = {id: null, name: "Inbox", icon: "inbox", color: "charcoal"};

function choices(prefix, data) {
    return prefix === "@" ? data.labels : [inboxProject, ...data.projects];
}

function namedAt(text, data) {
    const prefix = text.match(/^[#@]\s*/)[0];
    const rest = text.slice(prefix.length).toLowerCase();
    const item = choices(prefix[0], data)
        .filter(i => rest.startsWith(i.name.toLowerCase()) && endsWord(rest, i.name.length))
        .sort((a, b) => b.name.length - a.name.length)[0];
    if (item) return {
        field: prefix[0] === "#" ? "project" : "labels", value: item.id,
        length: prefix.length + item.name.length, item,
    };
}

// Match at word boundaries only. Email addresses, URL fragments and unknown
// project/label names must round-trip as ordinary text.
export function recognize(text, data, today, now = reminderClock("America/Chicago")) {
    const tokens = [];
    let end = 0;
    for (const word of text.matchAll(/\S+/g)) {
        const start = word.index;
        if (start < end) continue;
        const rest = text.slice(start);
        let match;
        if (rest.startsWith("!")) {
            const prefix = rest.match(/^![ \t]*/)[0];
            const reminder = reminderAt(rest.slice(prefix.length), today, now);
            if (reminder) match = {field: "reminders", value: reminder.value, length: prefix.length + reminder.length};
        } else if (/^[#@]/.test(rest)) match = namedAt(rest, data);
        else if (/^p[1-4]/i.test(rest)) match = {field: "priority", value: Number(rest[1]), length: 2};
        else match = repeatAt(rest) || dateAt(rest, today) || timeAt(rest);
        if (!match || !endsWord(rest, match.length)) continue;
        end = start + match.length;
        tokens.push({...match, start, end, text: text.slice(start, end)});
    }
    return tokens;
}

export function withoutTokens(text, tokens) {
    let result = "";
    let cursor = 0;
    for (const token of tokens) {
        result += text.slice(cursor, token.start);
        cursor = token.end;
        if (/\s$/.test(result)) {
            if (/\s/.test(text[cursor])) cursor++;
            else if (/[,;.!?)]/.test(text[cursor])) result = result.trimEnd();
        }
    }
    return (result + text.slice(cursor)).trim();
}

// Match only text entered in this edit. Mask saved words with a non-name
// character, preserving offsets and the separators used by withoutTokens.
const savedChar = "\0";

export function editTitle(original) {
    let previous = original;
    let search = original.replace(/(?<!\S)!|[^\s,;.!?)]/g, savedChar);
    return {
        update(text, caret = text.length, inserted = "") {
            if (text === previous && !inserted) return search;
            // An input event replaces a contiguous range. Use the caret to
            // disambiguate inserting an identical word before a saved one.
            const limit = Math.min(previous.length, text.length);
            // A replacement can start with the same letters as the selection
            // (e.g. typing p1 over p2). Count the whole insertion as new text.
            const beforeCaret = caret - Math.max(inserted.length, text.length - previous.length);
            let start = 0, tail = 0;
            while (start < beforeCaret && previous[start] === text[start]) start++;
            while (tail < Math.min(limit - start, text.length - caret) && previous.at(-1 - tail) === text.at(-1 - tail)) tail++;
            search = search.slice(0, start) + text.slice(start, text.length - tail) + search.slice(previous.length - tail);
            previous = text;
            return search;
        },
        remove(tokens) {
            // A manual picker change can remove several nonadjacent shortcuts.
            search = withoutTokens(search, tokens);
            previous = withoutTokens(previous, tokens);
            return previous;
        },
    };
}

export function resolveFields(defaults, tokens, today, savedRecurrence = "") {
    const result = {...defaults, labels: new Set(defaults.labels)};
    if (defaults.reminders) result.reminders = [...defaults.reminders];
    for (const {field, value} of tokens) {
        if (field === "labels") result.labels.add(value);
        else if (field === "reminders") (result.reminders ??= []).push(value);
        else result[field] = value;
        if (field === "due" && !value) {
            result.time = "";
            if (result.recurrence) result.recurrence = "";
        }
    }
    // As in ScheduleForm, a one-off reschedule keeps its date and repeat anchor.
    if (result.recurrence && (!result.due || result.recurrence.toLowerCase() !== savedRecurrence.toLowerCase())) {
        result.due = firstDue(result.recurrence, result.due || today);
    }
    if (result.time && !result.due) result.due = today;
    return result;
}

function namedOptions(prefix, data, name, allowCreate) {
    const term = name.toLowerCase();
    const rank = name => name === term ? -1 : name.indexOf(term);
    const items = choices(prefix, data)
        .filter(i => i.name.toLowerCase().includes(term))
        .sort((a, b) => rank(a.name.toLowerCase()) - rank(b.name.toLowerCase()));
    if (allowCreate && name && name.length <= 80 && items[0]?.name.toLowerCase() !== term) {
        items.push({create: true, kind: prefix === "@" ? "label" : "project", name});
    }
    return items;
}

export function projectOptions(data, name) {
    return namedOptions("#", data, name, true);
}

function reminderOptions(raw, {today, now, timed}) {
    const name = raw.trimStart().toLowerCase();
    if (/\s$/.test(name) || name.includes(savedChar)) return [];
    const presets = ["10m", "30m", "1h", "tomorrow", "later"];
    if (timed) presets.unshift("0mb", "15mb", "30mb", "1hb");
    const names = new Set([name, ...presets.filter(p => p.startsWith(name))]);
    if (/^\d{1,3}$/.test(name)) {
        for (const unit of ["m", "h", "am", "pm"]) names.add(name + unit);
        if (timed) names.add(name + "mb");
    }
    const items = [];
    for (const candidate of names) {
        const parsed = reminderAt(candidate, today, now);
        if (parsed?.length !== candidate.length) continue;
        const label = reminderLabel(reminderValue(parsed.value, timed), today);
        if (items.some(item => item.label === label)) continue;
        items.push({kind: "reminder", name: candidate, label});
    }
    if (!name) items.splice(timed ? 4 : items.length, 0, {kind: "reminder", custom: true, label: "Pick a date and time"});
    return items;
}

// Suggestions follow the caret, including when correcting the middle of a task.
export function suggest(text, caret, data, schedule) {
    const before = text.slice(0, caret);
    const bang = before.match(/(?:^|\s)!([^!#@\n]*)$/);
    if (bang) {
        const items = reminderOptions(bang[1], schedule ?? {
            today: dayInZone("America/Chicago"), now: reminderClock("America/Chicago"),
        });
        if (items.length) return {prefix: "!", start: caret - bang[1].length - 1, items};
    }
    const match = before.match(/(?:^|\s)([#@])([^\s#@]*(?:\s+[^#@]*)?)$/);
    if (!match || match[2].includes(savedChar)) return null;
    const [, prefix, raw] = match;
    const name = raw.trimStart();
    const term = name.toLowerCase();
    // Offer creation for one complete word. Keep matching existing multiword
    // names, and leave punctuation such as the comma in "#Work," in the title.
    const canCreate = !/\s|[,;.!?)]$/.test(name) && (text[caret] === savedChar || endsWord(text, caret));
    const items = namedOptions(prefix, data, name, canCreate);
    if (!items.length) return null;
    return {prefix, start: caret - raw.length - 1, term, items};
}

export function completionRange(text, caret, start, tokens) {
    const existing = tokens.find(t => t.start === start);
    // Complete the typed word up to any saved text, even from its middle.
    const typed = text.slice(caret).split(savedChar, 1)[0];
    const remaining = typed.match(/^[^\s,;.!?)]*/)[0];
    const end = Math.max(existing?.end ?? 0, caret + remaining.length);
    const space = end === text.length || text[end] === savedChar;
    return {end, space};
}
