import test from "node:test";
import assert from "node:assert/strict";
import {
  age, capacity, hours, metric, segments, status, summary, volume, weeklySeries,
} from "../fleet/static/fleet/metrics.js";
import {grid, details} from "../fleet/static/fleet/components.js";
import {weeklyChart, trendPanel} from "../fleet/static/fleet/charts.js";

const days = Array.from({length:7}, (_,i) => ({date:"2026-12-" + (11+i), minutes:1440}));
const d = {
  name:"Example", key:"sample", kind:"laptop", hostname:"workstation",
  specs:{}, ip:"192.0.2.1", online:true, reported:1000,
  now:{cpu:0,mem:[2*2**30,8*2**30],disk:[89e9,100e9],down:0,up:0},
  today:0, trend:Array(96).fill(null), hour:Array(60).fill(null),
  week:[
    {active:0,observed:60,tracked:60,cpu:30,cpu_minutes:60,received:10,sent:15,seconds:10},
    {active:42,observed:180,tracked:180,cpu:10,cpu_minutes:180,received:0,sent:0,seconds:60},
    null,null,null,null,null,
  ]
};
const data = {machines:[d], days, as_of:1030};

test("weights CPU by sampled minutes and keeps partial totals honest", () => {
  assert.equal(summary(d,"load",days).value,15);
  assert.equal(summary(d,"up",days).title,"4h");
  assert.equal(summary(d,"up",days).caption,"Partial coverage");
  assert.equal(summary(d,"active",days).title,"42m");
  assert.equal(summary(d,"transfer",days).value,25);
  assert.deepEqual(weeklySeries(d,"active").slice(0,3),[0,42,null]);
});

test("distinguishes an idle day from a day without activity measurement", () => {
  const missing = {...d,week:[{active:null,observed:5}]};
  assert.equal(summary(missing,"active",days).caption,"Not tracked");
  assert.equal(summary({...d,week:[]},"active",days).caption,"No readings");
  const chart = weeklyChart(d,"active",days);
  assert.match(chart,/0m/);
  assert.match(chart,/af-unknown/);
  assert.match(chart,/4h observed out of 168h/);
});

test("shows measured zeros and different units for installed memory and disk", () => {
  assert.equal(metric(d,"cpu",days).title,"0%");
  assert.equal(metric(d,"mem",days).caption,"2 / 8 GB");
  assert.equal(metric(d,"disk",days).free,11e9);
  assert.equal(metric({...d,now:null},"mem",days).title,"—");
  assert.equal(capacity(100e9,1e12),"0.1 / 1 TB");
  assert.equal(volume(0),"0 B");
  assert.equal(volume(null),"—");
  assert.equal(hours(64,true),"1:04");
  assert.equal(age(400),"6m ago");
});

test("breaks line segments over missing intervals, keeping isolated points", () => {
  const same = x => x;
  assert.deepEqual(segments([null,0,1,null,3],same,same),[[[1,0],[2,1]],[[4,3]]]);
  assert.match(trendPanel(d,"cpu",true),/No readings/);
  assert.match(trendPanel({...d,hour:[{cpu:0}]},"cpu",true),/af-spark/);
});

test("stale report, disconnected and status unknown render independently", () => {
  const stale = {...d,now:null};
  assert.equal(status(stale),"Connected");
  assert.equal(status({...d,online:null}),"Unknown");
  assert.equal(status({...d,online:false}),"Offline");
  assert.match(grid({...data,machines:[stale]},false),/Last report 30s ago/);
  assert.match(grid({...data,machines:[{...stale,reported:null}]},false),/Awaiting first/);
});

test("does not mark an unobserved week as seven zeroes or include today in totals", () => {
  const fresh = {...d,week:Array(7).fill(null),observed_today:7,active_today:0};
  assert.match(grid({...data,machines:[fresh]},true),/Included after midnight/);
  assert.match(weeklyChart(fresh,"active",days),/0m active/);
  assert.equal(summary(fresh,"up",days).value,null);
});

test("device names and untrusted device inventory are escaped", () => {
  const attack = '"><img src=x onerror="bad()">';
  const item = {...d,name:attack,hostname:attack,specs:{graphics:attack,cores:attack,interface:attack,source:attack}};
  const page = {...data,machines:[item]};
  for (const markup of [grid(page,false),details(page,item,false,"disk",false)]) {
    assert.doesNotMatch(markup,/<img/);
    assert.match(markup,/&lt;img/);
    assert.match(markup,/af-warning/);
  }
});

test("monthly provider quota only appears with explicit quota data", () => {
  assert.doesNotMatch(trendPanel(d,"net",true),/Monthly allowance/);
  assert.match(trendPanel({...d,quota:{limit_gb:100,used_gb:5}},"net",true),/5.00%/);
  assert.match(trendPanel({...d,quota:{limit_gb:100,used_gb:5,as_of:"2026-12-18"}},"net",true),/Saved Dec 18/);
  assert.doesNotMatch(trendPanel({...d,quota:{limit_gb:100,used_gb:5}},"cpu",true),/Monthly allowance/);
});

test("services stay separate from connectivity, redact unknown values and appear only in Now", () => {
  const live = {...d, name:"<screen>", services_at:1025, services:{
    chromium:"waiting", gunicorn:"running", nginx:"stopped", collector:"<script>", secret:"value",
  }};
  const page = {...data, machines:[live]};
  for (const markup of [grid(page,false), details(page,live,false,"cpu",false)]) {
    assert.match(markup, /1 of 4 running/);
    assert.match(markup, /Waiting for Bridge/);
    assert.match(markup, /Stopped/);
    assert.match(markup, /Unknown/);
    assert.doesNotMatch(markup, /<screen>|<script>|secret/);
  }
  assert.doesNotMatch(grid(page,true), /af-services/);
  assert.doesNotMatch(grid(data,false), /af-services/);
  assert.match(grid({...data, machines:[{...live,online:false}]},false), /0 of 4 running/);
});
