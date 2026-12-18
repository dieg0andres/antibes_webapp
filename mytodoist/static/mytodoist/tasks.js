// Calendar days are floating Chicago dates. UTC arithmetic avoids DST shifts.
export function dayInZone(zone, date = new Date()) {
    return new Intl.DateTimeFormat("sv-SE", {
        timeZone: zone, year: "numeric", month: "2-digit", day: "2-digit",
    }).format(date);
}

export function offset(day, delta) {
    const d = new Date(day + "T12:00:00Z");
    d.setUTCDate(d.getUTCDate() + delta);
    return d.toISOString().slice(0, 10);
}

export function monday(day) {
    return offset(day, -((new Date(day).getUTCDay() + 6) % 7));
}

export function dateChoices(today) {
    const saturday = offset(monday(today), 5);
    return {
        "Today": today, "Tomorrow": offset(today, 1),
        "This weekend": today >= saturday ? today : saturday,
        "Next Monday": offset(monday(today), 7),
        "In one week": offset(today, 7), "No date": "",
    };
}

export function formatDay(day, options) {
    return new Date(day).toLocaleDateString("en-GB", {timeZone: "UTC", ...options});
}

export function relative(day, today) {
    if (!day) return "No date";
    if (day === today) return "Today";
    if (day === offset(today, 1)) return "Tomorrow";
    if (day === offset(today, -1)) return "Yesterday";
    return formatDay(day, {day: "numeric", month: "short",
        year: day.slice(0, 4) === today.slice(0, 4) ? undefined : "numeric"});
}

export function dateMatch(day, rule, today) {
    switch (rule) {
        case "none": return !day;
        case "overdue": return Boolean(day) && day < today;
        case "today": return day === today;
        case "tomorrow": return day === offset(today, 1);
        case "day-after": return day === offset(today, 2);
        case "week": return day >= today && day < offset(today, 7);
        default: return true;
    }
}

export function matches(task, rule, today) {
    return (!rule.project_id || task.project_id === rule.project_id)
        && (!rule.inbox || !task.project_id)
        && (!rule.priority || task.priority === rule.priority)
        && (!rule.label_id || task.labels.includes(rule.label_id))
        && dateMatch(task.due, rule.date, today)
        && (!rule.keyword || (task.title + " " + task.description).toLowerCase().includes(rule.keyword.toLowerCase()));
}

export function inView(task, view, today) {
    switch (view.kind) {
        case "plan":
            if (task.completed) return false;
            if (view.date) return dateMatch(task.due, view.date, today);
            return Boolean(task.due) && task.due >= view.from && task.due <= view.to
                && matches(task, view, today);
        case "today": return Boolean(task.due) && task.due <= today;
        case "upcoming": return Boolean(task.due);
        case "inbox": return !task.project_id;
        case "project": return task.project_id === view.id;
        case "label": return task.labels.includes(view.id);
        case "filter": return matches(task, view, today);
        default: return false;
    }
}

export function sortTasks(tasks, sort) {
    const due = t => (t.due || "9999-12-31") + (t.time || "24:00");
    return [...tasks].sort((a, b) => {
        if (a.completed !== b.completed) return a.completed ? 1 : -1;
        if (sort === "name") return a.title.localeCompare(b.title);
        if (sort === "added") return b.id - a.id;
        const priority = a.priority - b.priority;
        const byDate = due(a).localeCompare(due(b));
        if (sort === "date") return byDate || priority || a.id - b.id;
        if (sort === "priority") return priority || byDate || a.id - b.id;
        return priority || (a.time || "24").localeCompare(b.time || "24") || a.id - b.id;
    });
}

export function searchTasks(tasks, query, projects, labels) {
    const words = query.trim().toLowerCase().split(/\s+/);
    return tasks.filter(task => {
        const project = projects.find(p => p.id === task.project_id)?.name.toLowerCase() || "inbox";
        const tags = labels.filter(l => task.labels.includes(l.id)).map(l => l.name.toLowerCase());
        const text = [task.title, task.description, project, ...tags].join(" ").toLowerCase();
        return words.every(word => {
            if (word.startsWith("#")) return project.includes(word.slice(1));
            if (word.startsWith("@")) return tags.some(tag => tag.includes(word.slice(1)));
            if (/^p[1-4]$/.test(word)) return task.priority === Number(word[1]);
            return text.includes(word);
        });
    });
}

export function defaultsFor(view, today) {
    const task = {priority: 4, project_id: null, labels: [], due: ""};
    if (view.kind === "today" || view.kind === "upcoming") task.due = today;
    if (view.kind === "project") task.project_id = view.id;
    if (view.kind === "label") task.labels = [view.id];
    if (view.kind === "plan") {
        task.due = view.from || "";
        task.project_id = view.project_id || null;
        task.priority = view.priority || 4;
    }
    if (view.kind === "filter") {
        task.project_id = view.project_id;
        task.labels = view.label_id ? [view.label_id] : [];
        task.priority = view.priority || 4;
        const delta = {today: 0, tomorrow: 1, "day-after": 2, week: 0, overdue: -1}[view.date];
        if (delta !== undefined) task.due = offset(today, delta);
    }
    return task;
}
