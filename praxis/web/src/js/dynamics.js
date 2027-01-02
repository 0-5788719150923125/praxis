/**
 * Praxis Web - Learning Dynamics Visualization
 * Tracks per-layer gradient flow, update ratios, and per-expert dynamics.
 */

import { state, CONSTANTS, chartLineColor, currentAccentHue } from './state.js';
import { fetchAPI } from './api.js';
import { createTabHeader, pdfButton } from './components.js';
import { formatRelativeTime, initChartDeck, applyChartTheme, upsertChart, formatAxisTick } from './charts.js';
import { sampleColormap } from './colormaps.js';
import { dedupe, hasRealContent } from './prefetch.js';
import { renderInnerWorld } from './world.js';

// Chart instances
export const dynamicsCharts = {};

// Layer toggle state
export const dynamicsLayerState = {};

/**
 * Get theme-appropriate colors
 */
function getThemeColors(forceTheme) {
    const theme = forceTheme || state.theme;
    const isDark = theme === 'dark';
    return {
        textColor: isDark ? '#e0e0e0' : '#1f1f1f',
        gridColor: isDark ? 'rgba(255, 255, 255, 0.12)' : 'rgba(0, 0, 0, 0.12)',
        tooltipBg: isDark ? '#1e1e1e' : '#ffffff'
    };
}

/**
 * Update chart colors for theme changes
 */
export function updateDynamicsChartColors() {
    Object.values(dynamicsCharts).forEach(applyChartTheme);
}

/**
 * Load the list of runs that have dynamics data, for the picker dropdown.
 * Filters /api/runs to entries with has_dynamics=true. Idempotent.
 */
async function loadAvailableDynamicsRuns() {
    try {
        const response = await fetch('/api/runs');
        if (!response.ok) return [];
        const data = await response.json();
        const all = data.runs || [];
        state.dynamics.availableRuns = all.filter(r => r.has_dynamics);
        return state.dynamics.availableRuns;
    } catch (error) {
        console.error('[Dynamics] Failed to load run list:', error);
        return [];
    }
}

/**
 * Toggle the dropdown open/closed.
 */
export function toggleDynamicsRunSelector() {
    state.dynamics.runSelectorOpen = !state.dynamics.runSelectorOpen;
    const dropdown = document.getElementById('dynamics-run-selector-dropdown');
    if (dropdown) {
        dropdown.style.display = state.dynamics.runSelectorOpen ? 'block' : 'none';
    }
    // The header is only rebuilt when the card set changes, so the step counts
    // in these rows would otherwise sit at whatever they were on first render.
    // Re-fetch on open and repaint the rows in place.
    if (state.dynamics.runSelectorOpen) {
        loadAvailableDynamicsRuns().then(refreshDynamicsRunList).catch(() => {});
    }
}

/**
 * Repaint the dynamics run rows from state.dynamics.availableRuns without
 * rebuilding the header.
 */
function refreshDynamicsRunList() {
    const list = document.querySelector('#dynamics-run-selector-dropdown .run-selector-list');
    if (!list) return;
    list.innerHTML = renderDynamicsRunItems();
}

/**
 * Select a run (single-select); null = current run.
 */
export function selectDynamicsRun(hash) {
    state.dynamics.selectedRun = hash || null;
    state.dynamics.runSelectorOpen = false;
    state.dynamics.loaded = false;
    loadDynamicsWithCharts(true);
}

/**
 * Load and render learning dynamics
 */
export async function loadDynamicsWithCharts(force = false) {
    await dedupe('tab:dynamics', () => loadDynamicsInner(force));
}

async function loadDynamicsInner(force) {
    if (state.dynamics.loaded && !force) {
        return;
    }

    const container = document.getElementById('dynamics-container');
    if (!container) return;

    if (!hasRealContent(container)) {
        container.innerHTML = '<div class="loading-placeholder">Loading learning dynamics...</div>';
    }

    try {
        await loadAvailableDynamicsRuns();
        // A poll that finds no structural change leaves the header standing,
        // so push the fresh step counts into the existing rows.
        refreshDynamicsRunList();
        const runQuery = state.dynamics.selectedRun
            ? `&runs=${encodeURIComponent(state.dynamics.selectedRun)}`
            : '';
        const response = await fetch(`/api/dynamics?since=0&limit=1000${runQuery}`);

        if (!response.ok) {
            throw new Error(`API returned ${response.status}`);
        }

        const data = await response.json();

        if (data.status === 'no_data' || !data.runs || data.runs.length === 0) {
            // No run yet: still render the tab (activation curves load on their own);
            // just show whatever cards have data, never a "no data" banner.
            await renderDynamicsCharts({}, container);
            return;
        }

        state.dynamics.data = data.runs[0];
        const steps = data.runs[0].dynamics?.steps || [];
        if (steps.length > 0) {
            state.dynamics.lastStep = Math.max(...steps);
        }

        await renderDynamicsCharts(data.runs[0], container);
        state.dynamics.loaded = true;

        console.log(`[Dynamics] Loaded ${steps.length} data points`);

    } catch (error) {
        console.error('[Dynamics] Failed to load:', error);
        container.innerHTML = `
            <div class="error-message">
                <h3>Error Loading Dynamics</h3>
                <p>${error.message}</p>
            </div>
        `;
    }
}

/**
 * One row per run with dynamics data: hash, badge, step count, relative time.
 */
function renderDynamicsRunItems() {
    const runs = state.dynamics.availableRuns || [];
    const selected = state.dynamics.selectedRun;
    const activeRun = runs.find(r => r.hash === selected)
        || runs.find(r => r.is_current)
        || runs[0];
    return runs.map(run => {
        const isActive = run.hash === (activeRun ? activeRun.hash : null);
        const time = formatRelativeTime(run.metrics_updated);
        const badge = run.is_current ? ' <span style="opacity: 0.6; font-size: 0.8em;">(active)</span>' : '';
        return `
            <label class="run-selector-item">
                <input type="radio" name="dynamics-run" ${isActive ? 'checked' : ''} data-dynamics-run-hash="${run.hash}">
                <span class="run-label">${run.hash}${badge}</span>
                <span class="run-steps">${run.num_steps} steps &middot; ${time}</span>
            </label>
        `;
    }).join('');
}

/**
 * Build the single-select runs dropdown (HTML string). Uses the same
 * .run-selector-* CSS as the Research tab, scoped via a #dynamics- prefix
 * so events can target the dynamics picker specifically.
 */
function renderDynamicsRunSelector() {
    const runs = state.dynamics.availableRuns || [];
    if (runs.length === 0) return '';

    const selected = state.dynamics.selectedRun;
    const activeRun = runs.find(r => r.hash === selected)
        || runs.find(r => r.is_current)
        || runs[0];
    const label = activeRun ? activeRun.hash : 'Run';

    return `
        <div class="run-selector-wrapper">
            <button class="run-selector-button" id="dynamics-run-selector-btn">
                <svg xmlns="http://www.w3.org/2000/svg" width="16" height="16" fill="currentColor" viewBox="0 0 16 16">
                    <path d="M8 1a7 7 0 1 0 4.95 11.95l.707.707A8.001 8.001 0 1 1 8 0v1z"/>
                    <path d="M7.5 3a.5.5 0 0 1 .5.5v5.21l3.248 1.856a.5.5 0 0 1-.496.868l-3.5-2A.5.5 0 0 1 7 9V3.5a.5.5 0 0 1 .5-.5z"/>
                </svg>
                Run: ${label}
            </button>
            <div class="run-selector-dropdown" id="dynamics-run-selector-dropdown" style="display: none;">
                <div class="run-selector-header">Select Run</div>
                <div class="run-selector-list">
                    ${renderDynamicsRunItems()}
                </div>
            </div>
        </div>
    `;
}


// ─── Metric detection helpers ───────────────────────────────────────────────

/**
 * Caller tag for a card title: which component raised the metric. Takes the
 * producing class names feeding the card and renders " (Primary, et al)".
 * "et al" appears only when 2+ distinct producers contribute (or when a
 * family explicitly aggregates many instances of one class via forceEtAl).
 */
function callerTag(callers, forceEtAl = false) {
    const list = (callers || []).filter(Boolean);
    if (!list.length) return '';
    const counts = {};
    list.forEach(n => { counts[n] = (counts[n] || 0) + 1; });
    const primary = Object.keys(counts).sort((a, b) => counts[b] - counts[a])[0];
    const etAl = forceEtAl || new Set(list).size > 1;
    return ` <span class="chart-caller">(${primary}${etAl ? ', et al' : ''})</span>`;
}

/**
 * Compile the backend Dynamics chart registry into family configs:
 * key_pattern -> RegExp, derived canvas id, sorted by order.
 */
function buildDynamicsFamilyConfigs(registry) {
    return (registry || [])
        .slice()
        .sort((a, b) => (a.order ?? 0) - (b.order ?? 0))
        .map(e => ({
            key: e.key,
            type: e.type,
            title: e.title || e.key,
            subtitle: e.subtitle || '',
            keyPattern: e.key_pattern ? new RegExp(e.key_pattern) : null,
            layerToggles: !!e.layer_toggles,
            legend: !!e.legend,
            order: e.order ?? 0,
            caller: e.caller || '',
            callerEtAl: !!e.caller_et_al,
            canvasId: `dynamics-${e.key.replace(/_/g, '-')}`,
        }));
}

/** A family is present when any dynamics key matches its pattern. */
function familyPresent(config, dynamics) {
    return !!config.keyPattern &&
        Object.keys(dynamics).some(k => config.keyPattern.test(k));
}

/**
 * Layer indices for the toggle UI: the union of layer numbers across every
 * present layer-toggle family, read from the registry patterns rather than
 * hardcoded metric names.
 */
function detectLayerIndices(dynamics, configs) {
    const layerFamilies = configs.filter(c => c.layerToggles);
    const layers = new Set();
    Object.keys(dynamics).forEach(k => {
        if (!layerFamilies.some(c => c.keyPattern.test(k))) return;
        const m = k.match(/layer_(\d+)/);
        if (m) layers.add(parseInt(m[1]));
    });
    return Array.from(layers).sort((a, b) => a - b);
}

// type -> builder adapter. Builders are declared below (hoisted); each
// takes (canvasId, dynamics). Layer-dependent ones read the live toggle
// selection from dynamicsLayerState.
const DYNAMICS_FAMILY_RENDERERS = {
    layer_grad_norms: (id, dyn) => createLayerGradNormsChart(id, dyn, dynamicsLayerState.allLayers),
    layer_update_ratio: (id, dyn) => createLayerUpdateRatioChart(id, dyn, dynamicsLayerState.allLayers),
    expert_grad_norms: (id, dyn) => createExpertGradNormsChart(id, dyn, dynamicsLayerState.allLayers),
    expert_grad_vars: (id, dyn) => createExpertGradVarsChart(id, dyn, dynamicsLayerState.allLayers),
    task_weights: (id, dyn) => createTaskWeightsChart(id, dyn, detectTaskWeightKeys(dyn)),
    seq_mix: (id, dyn) => createSeqMixChart(id, dyn, detectSeqMixKeys(dyn)),
    halting_hist: (id, dyn) => createHaltingHistogramChart(id, dyn, detectHaltingBuckets(dyn)),
    width_profile: (id, dyn) => createWidthProfileChart(id, dyn, detectWidthDepths(dyn)),
    width_evolution: (id, dyn) => createWidthEvolutionChart(id, dyn, detectWidthDepths(dyn)),
};

function buildDynamicsFamilyCard(config, desc, allLayers) {
    const legendHTML = config.legend
        ? `<div class="chart-legend" id="${config.canvasId}-legend"></div>`
        : '';
    // No per-card "Layers:" toolbar: the chart legend already toggles
    // series, and the duplicate filter row was pure noise.
    const togglesHTML = '';
    return `
        <div style="margin-top: 2rem;">
            <div class="chart-card" data-card-key="${config.key}">
                <div class="chart-title">${config.title}${callerTag(config.caller ? [config.caller] : [], config.callerEtAl)}</div>
                <div class="chart-subtitle">${desc(config.key, config.subtitle)}</div>
                ${togglesHTML}
                <div class="chart-wrapper" style="height: 400px;">
                    <canvas id="${config.canvasId}"></canvas>
                </div>
                ${legendHTML}
            </div>
        </div>
    `;
}

function mountDynamicsFamily(config, dynamics) {
    if (!document.getElementById(config.canvasId)) return;
    const render = DYNAMICS_FAMILY_RENDERERS[config.type];
    if (render) render(config.canvasId, dynamics);
}

/** Task-weight series arrive as `task_weight_<name>` keys. */
function detectTaskWeightKeys(dynamics) {
    return Object.keys(dynamics)
        .filter(k => k.startsWith('task_weight_'))
        .sort();
}

/** Per-multiplier sampling-probability keys for the sequence-length mix,
 * sorted by multiplier (seq_prob_x1, seq_prob_x2, ...). */
function detectSeqMixKeys(dynamics) {
    return Object.keys(dynamics)
        .filter(k => /^seq_prob_x\d+$/.test(k))
        .sort((a, b) => parseInt(a.match(/\d+/)[0]) - parseInt(b.match(/\d+/)[0]));
}

/**
 * Detect halting histogram buckets. Returns {rs, maxLoops} or null if
 * no halting metrics are present (non-KL strategies, or not yet logged).
 */

function detectHaltingBuckets(dynamics) {
    const rs = new Set();
    Object.keys(dynamics).forEach(k => {
        const m = k.match(/^halting\/(train|eval)_r_(\d+)$/);
        if (m) rs.add(parseInt(m[2]));
    });
    if (rs.size === 0) return null;
    const sorted = Array.from(rs).sort((a, b) => a - b);
    return { rs: sorted, maxLoops: sorted[sorted.length - 1] };
}

/** Depth indices present in the mixture-of-widths profile series. */
function detectWidthDepths(dynamics) {
    const depths = new Set();
    Object.keys(dynamics).forEach(k => {
        const m = k.match(/^width\/active_d(\d+)$/);
        if (m) depths.add(parseInt(m[1]));
    });
    if (depths.size === 0) return null;
    return Array.from(depths).sort((a, b) => a - b);
}

/**
 * Pull the latest non-null value from a metric series.
 */
// ─── Scalar-metric manifest (data-driven dashboard) ────────────────────────
//
// Entries in ``descriptions`` whose value is an object with a ``chart`` hint
// opt the metric into auto-rendering. Each chart hint may carry:
//   title:    chart title text
//   y_label:  y-axis label
//   y_scale:  'linear' (default) or 'logarithmic'
//   group:    section key used to cluster related metrics together
//   group_order: where this section sorts cross-tab (lower = earlier); set on
//                one of a group's charts. Default middle, then alphabetical.
//   order:    integer ordering within the group (default 0)
//   series_group: metrics sharing this key render as lines on ONE chart
//                 (lowest-order member supplies title/axis/subtitle)
//   series_label: this metric's legend label within its series_group
//
// Bespoke chart types (heatmaps, histograms, stacked-per-task series) stay
// hardcoded - the manifest only handles scalar time-series.

// Cross-tab group ordering (lower = earlier). A group's position is whatever
// `group_order` its producer declares in metric_descriptions - co-located with
// the metrics, so no producer names live here. The two generic catch-all
// buckets (un-grouped charts / snapshots) trail last; everything else without a
// declared order sits in the middle and falls back to alphabetical.
const TRAILING_GROUPS = { misc: 900, snapshots: 950 };
const DEFAULT_GROUP_ORDER = 500;

// Smallest group_order any member declares wins (producers conventionally tag
// their lowest-order chart); absent that, the trailing default, else the middle.
const groupOrder = (name, members) => {
    const declared = members
        .map((m) => (m.chart || m.snap || {}).group_order)
        .filter((n) => Number.isFinite(n));
    if (declared.length) return Math.min(...declared);
    return TRAILING_GROUPS[name] ?? DEFAULT_GROUP_ORDER;
};

// One manifest for both scalar charts and non-scalar snapshots, grouped so a
// group's cards (e.g. all "halo") render together. Each value is
// ``{scalars, snaps}``; groups are returned by declared group_order, then name.
function buildMetricManifest(descriptions) {
    const groups = new Map();
    const ensure = (g) => {
        if (!groups.has(g)) groups.set(g, { scalars: [], snaps: [] });
        return groups.get(g);
    };
    for (const [key, entry] of Object.entries(descriptions || {})) {
        if (!entry || typeof entry !== 'object') continue;
        const { chart, snapshot: snap } = entry;
        if (chart && typeof chart === 'object') {
            ensure(chart.group || 'misc').scalars.push(
                { key, chart, description: entry.description, caller: entry.caller });
        }
        if (snap && typeof snap === 'object') {
            ensure(snap.group || 'snapshots').snaps.push(
                { key, snap, description: entry.description, caller: entry.caller });
        }
    }
    for (const g of groups.values()) {
        g.scalars.sort((a, b) => (a.chart.order ?? 0) - (b.chart.order ?? 0));
        g.snaps.sort((a, b) => (a.snap.order ?? 0) - (b.snap.order ?? 0));
    }
    const members = (g) => [...g.scalars, ...g.snaps];
    return new Map([...groups.entries()].sort((a, b) =>
        groupOrder(a[0], members(a[1])) - groupOrder(b[0], members(b[1]))
        || a[0].localeCompare(b[0])));
}

// A scalar metric is "present" only if the run logged a finite value for it.
// The manifest declares more metrics than any single setup emits (e.g. the
// Adam-only second-moment optimizer cards stay empty under Lion), so prune to
// what has data before rendering rather than showing dead cards.
function metricHasData(dynamics, key) {
    const series = dynamics[key];
    return Array.isArray(series) &&
        series.some(v => v !== null && v !== undefined && Number.isFinite(v));
}

function pruneManifestToData(manifest, dynamics) {
    const pruned = new Map();
    for (const [group, g] of manifest) {
        // Scalars need logged data; snapshots are fetched live so they always
        // pass through. Keep the group if either survives.
        const scalars = g.scalars.filter(e => metricHasData(dynamics, e.key));
        if (scalars.length || g.snaps.length) pruned.set(group, { scalars, snaps: g.snaps });
    }
    return pruned;
}

function canvasIdForMetric(key) {
    return `dynamics-${key.replace(/_/g, '-')}`;
}

// Collapse a section's entries into render items: entries sharing a
// ``series_group`` become one multi-line chart (its lowest-order member,
// which appears first since entries are pre-sorted, leads the title/axis);
// the rest stay as single-series charts.
function seriesItemsFor(entries) {
    const items = [];
    const byGroup = new Map();
    for (const entry of entries) {
        const sg = entry.chart.series_group;
        if (!sg) {
            items.push({ kind: 'single', ...entry });
            continue;
        }
        const label = entry.chart.series_label || entry.chart.title || entry.key;
        if (byGroup.has(sg)) {
            const item = items[byGroup.get(sg)];
            item.series.push({ key: entry.key, label });
            item.callers.push(entry.caller);
        } else {
            byGroup.set(sg, items.length);
            items.push({
                kind: 'multi',
                canvasId: `dynamics-series-${sg.replace(/_/g, '-')}`,
                lead: entry,
                series: [{ key: entry.key, label }],
                callers: [entry.caller],
            });
        }
    }
    return items;
}

function metricCardHTML(canvasId, title, subtitle, key) {
    return `
        <div style="margin-top: 2rem;">
            <div class="chart-card" data-card-key="${key || ''}">
                <div class="chart-title">${title}</div>
                <div class="chart-subtitle">${subtitle}</div>
                <div class="chart-wrapper" style="height: 400px;">
                    <canvas id="${canvasId}"></canvas>
                </div>
            </div>
        </div>
    `;
}

function buildManifestSectionsHTML(manifest, getDesc) {
    let html = '';
    for (const [, g] of manifest) {
        for (const item of seriesItemsFor(g.scalars)) {
            if (item.kind === 'multi') {
                const c = item.lead.chart;
                html += metricCardHTML(
                    item.canvasId,
                    (c.title || item.lead.key) + callerTag(item.callers),
                    getDesc(item.lead.key, item.lead.description || ''),
                    item.lead.key
                );
            } else {
                html += metricCardHTML(
                    canvasIdForMetric(item.key),
                    (item.chart.title || item.key) + callerTag([item.caller]),
                    getDesc(item.key, item.description || ''),
                    item.key
                );
            }
        }
        // The group's snapshots render right after its scalars (e.g. the HALO
        // energy ring sits with the HALO metrics).
        for (const s of g.snaps) {
            html += snapshotCardHTML(s.key, s.snap, getDesc(s.key, s.description || ''), s.caller);
        }
    }
    return html;
}

function mountManifestCharts(manifest, dynamics) {
    for (const [, g] of manifest) {
        for (const item of seriesItemsFor(g.scalars)) {
            if (item.kind === 'multi') {
                const c = item.lead.chart;
                if (!document.getElementById(item.canvasId)) continue;
                createMultiSeriesMetricChart(
                    item.canvasId,
                    dynamics,
                    item.series,
                    c.y_label || c.title || item.lead.key,
                    c.y_scale || 'linear'
                );
            } else {
                const canvasId = canvasIdForMetric(item.key);
                if (!document.getElementById(canvasId)) continue;
                createScalarMetricChart(
                    canvasId,
                    dynamics,
                    item.key,
                    item.chart.y_label || item.key,
                    item.chart.y_scale || 'linear'
                );
            }
        }
    }
}

// ─── Snapshot dispatcher (heatmaps, PCA grids, etc.) ───────────────────────
//
// Snapshot entries in ``descriptions`` carry a ``snapshot`` hint that picks
// a renderer from SNAPSHOT_RENDERERS. Backend payloads come from a single
// /api/classifier_snapshots fetch, keyed by metric name. New snapshot types add
// one entry to SNAPSHOT_RENDERERS and one entry to the classifier's
// ``dashboard_snapshots()``.

function snapshotEntries(descriptions) {
    const out = [];
    for (const [key, entry] of Object.entries(descriptions || {})) {
        if (!entry?.snapshot) continue;
        out.push({ key, snap: entry.snapshot, description: entry.description, caller: entry.caller });
    }
    out.sort((a, b) => (a.snap.order ?? 0) - (b.snap.order ?? 0));
    return out;
}

// ─── Harmonic sonification (Web Audio) ─────────────────────────────────────
// "Hear" the harmonic field: additive synthesis of its spectrum. Each temporal
// frequency f_t of the amp grid (summed over feature frequencies f_d) drives a
// sine partial of a harmonic series (base * (f_t+1)), amplitude from the
// spectrum - so the field's rhythm becomes a timbre. All in the browser from
// the already-fetched snapshot; no backend round-trip.
let _snapshotCache = {};
let _audioCtx = null;
let _audioStop = null;

function stopHarmonicAudio() {
    if (_audioStop) { _audioStop(); _audioStop = null; }
}

function playHarmonicAudio(spectrum, btn) {
    if (_audioStop) { stopHarmonicAudio(); return; }  // toggle off
    const grid = spectrum && spectrum.grid;
    if (!Array.isArray(grid) || !grid.length) return;
    const amps = grid.map(row => row.reduce((a, b) => a + Math.abs(b), 0));
    const amax = Math.max(...amps, 1e-9);
    try { _audioCtx = _audioCtx || new (window.AudioContext || window.webkitAudioContext)(); }
    catch (e) { return; }
    const ctx = _audioCtx;
    if (ctx.state === 'suspended') ctx.resume();

    const now = ctx.currentTime, dur = 2.6, base = 110;  // A2 fundamental
    const master = ctx.createGain();
    master.gain.value = 0;
    master.connect(ctx.destination);
    const oscs = [];
    for (let f = 1; f < amps.length; f++) {  // skip DC (f=0)
        const a = amps[f] / amax;
        if (a < 0.02) continue;
        const osc = ctx.createOscillator();
        osc.type = 'sine';
        osc.frequency.value = base * (f + 1);
        const g = ctx.createGain();
        g.gain.value = (a * 0.3) / Math.sqrt(f + 1);  // 1/sqrt rolloff so highs don't shriek
        osc.connect(g); g.connect(master);
        osc.start(now); osc.stop(now + dur);
        oscs.push(osc);
    }
    master.gain.setValueAtTime(0, now);
    master.gain.linearRampToValueAtTime(0.8, now + 0.06);
    master.gain.setValueAtTime(0.8, now + dur - 0.5);
    master.gain.linearRampToValueAtTime(0.0001, now + dur);

    if (btn) btn.classList.add('playing');
    _audioStop = () => {
        oscs.forEach(o => { try { o.stop(); } catch (e) {} });
        try { master.disconnect(); } catch (e) {}
        if (btn) btn.classList.remove('playing');
    };
    setTimeout(() => { stopHarmonicAudio(); }, dur * 1000 + 120);
}

function wireHarmonicListenButtons() {
    document.querySelectorAll('.harmonic-listen-btn').forEach(btn => {
        if (btn._wired) return;
        btn._wired = true;
        btn.addEventListener('click', () => playHarmonicAudio(_snapshotCache[btn.dataset.audioKey], btn));
    });
}

function snapshotCardHTML(key, snap, subtitle, caller) {
    // A listen control on the audible harmonic cards; it always synthesizes from
    // that branch's spectrum (real amplitudes), even from the traces card.
    const audible = /harmonic_(spectrum|traces)$/.test(key);
    const listen = audible
        ? `<button class="harmonic-listen-btn" data-audio-key="${key.replace(/harmonic_.*/, 'harmonic_spectrum')}" title="Hear the harmonic field (additive synthesis of its spectrum)"><span class="hl-icon">▶</span> listen</button>`
        : '';
    return `
        <div style="margin-top: 2rem;">
            <div class="chart-card" data-card-key="${key}">
                <div class="chart-title">${snap.title || key}${callerTag([caller])}${listen}</div>
                <div class="chart-subtitle">${subtitle}</div>
                <div class="chart-wrapper" style="height: 400px;">
                    <canvas id="${canvasIdForMetric(key)}"></canvas>
                </div>
            </div>
        </div>
    `;
}

async function mountSnapshotCharts(descriptions) {
    const entries = snapshotEntries(descriptions);
    if (entries.length === 0) return;

    let snapshots;
    try {
        const response = await fetch('/api/classifier_snapshots');
        if (!response.ok) throw new Error(`API returned ${response.status}`);
        const data = await response.json();
        if (data.status !== 'ok') return;
        snapshots = data.snapshots || {};
        _snapshotCache = snapshots;  // for the harmonic listen controls
    } catch (e) {
        console.error('[Dynamics] Snapshots failed to load:', e);
        return;
    }

    wireHarmonicListenButtons();

    for (const { key, snap } of entries) {
        const renderer = SNAPSHOT_RENDERERS[snap.renderer];
        if (!renderer) {
            console.warn(`[Dynamics] No renderer for snapshot "${key}" (renderer=${snap.renderer})`);
            continue;
        }
        const payload = snapshots[key];
        if (!payload) continue;
        const canvas = document.getElementById(canvasIdForMetric(key));
        if (!canvas) continue;
        canvas._snapshot = { key, renderer, payload, snap };
        drawSnapshot(canvas);
        watchSnapshotSize(canvas);
    }
}

/**
 * Draw a snapshot card at its wrapper's current size, or not at all.
 *
 * A wrapper with no layout (the Dynamics tab hidden, or the card not yet laid
 * out when an update lands) measures 0x0. Drawing then used to fall back to a
 * made-up 800x400, and CSS max-width squeezed only the width back to the
 * card: on a phone the drawing came out stretched tall, text included, until
 * an update happened to land while the card was visible. Undrawn cards are
 * drawn by watchSnapshotSize once they get a size.
 */
function drawSnapshot(canvas) {
    const job = canvas._snapshot;
    const wrapper = canvas.parentElement;
    if (!job || !wrapper) return;
    const w = wrapper.clientWidth, h = wrapper.clientHeight;
    if (w < 2 || h < 2) {
        canvas._snapshotSize = null;
        return;
    }
    canvas._snapshotSize = `${w}x${h}`;
    try {
        job.renderer(canvas, job.payload, job.snap);
    } catch (e) {
        console.error(`[Dynamics] Snapshot "${job.key}" render failed:`, e);
    }
}

// One observer for every snapshot wrapper: redraws a card when its wrapper
// first gets a size, or changes size (rotation, a deck resizing its cards).
let _snapshotResizeObserver = null;

function watchSnapshotSize(canvas) {
    const wrapper = canvas.parentElement;
    if (!wrapper || typeof ResizeObserver === 'undefined') return;
    if (!_snapshotResizeObserver) {
        _snapshotResizeObserver = new ResizeObserver((entries) => {
            for (const entry of entries) {
                const target = entry.target;
                if (!target.isConnected) {
                    _snapshotResizeObserver.unobserve(target);
                    continue;
                }
                const c = target.querySelector('canvas');
                if (!c || !c._snapshot) continue;
                if (`${target.clientWidth}x${target.clientHeight}` !== c._snapshotSize) drawSnapshot(c);
            }
        });
    }
    _snapshotResizeObserver.observe(wrapper);
}

function latestValue(series) {
    if (!Array.isArray(series)) return null;
    for (let i = series.length - 1; i >= 0; i--) {
        const v = series[i];
        if (v !== null && v !== undefined) return v;
    }
    return null;
}

// ─── Main render ────────────────────────────────────────────────────────────

/**
 * Render dynamics charts
 */
function renderDynamicsCharts(runData, container) {
    const dynamics = runData.dynamics || {};
    const steps = dynamics.steps || dynamics.step || [];
    // Backend-driven descriptions: each chart subtitle reads from this map
    // (key = metric or chart-group name) and falls back to the inline text.
    // Entries may be plain strings (legacy) or rich objects of shape
    // {description, chart?}; ``desc()`` accepts both forms.
    const descriptions = runData.descriptions || {};
    const desc = (key, fallback) => {
        const entry = descriptions[key];
        if (typeof entry === 'string') return entry;
        return entry?.description || fallback;
    };
    const manifest = pruneManifestToData(
        buildMetricManifest(descriptions), dynamics);

    // Build the present chart families from the backend registry, and stash
    // them so the layer-toggle handler re-renders exactly this set.
    const familyConfigs = buildDynamicsFamilyConfigs(runData.chart_registry)
        .filter(c => familyPresent(c, dynamics));
    dynamicsLayerState.familyConfigs = familyConfigs;

    const allLayers = detectLayerIndices(dynamics, familyConfigs);
    const expertCount = new Set(
        Object.keys(dynamics)
            .map(k => k.match(/expert_(\d+)/))
            .filter(Boolean)
            .map(m => parseInt(m[1]))
    ).size;

    dynamicsLayerState.allLayers = [...allLayers];

    // ── Header ──────────────────────────────────────────────────────────
    const metaParts = [`<span><strong>Points:</strong> ${steps.length}</span>`];
    if (expertCount > 0) {
        metaParts.push(`<span><strong>Experts:</strong> ${expertCount}</span>`);
    }

    const headerHTML = createTabHeader({
        additionalContent: renderDynamicsRunSelector(),
        buttons: [
            pdfButton('download-pdf-dynamics'),
        ],
        metadata: metaParts.join('\n')
    });

    // Structural fingerprint: rebuild the tab DOM only when the set of cards
    // changes. Data-only polls keep the deck (position, scroll, gestures) and
    // pour new data into the live Chart instances via upsertChart.
    const manifestFp = [...manifest.entries()]
        .map(([g, v]) =>
            `${g}:${v.scalars.map(s => s.key).join(',')};${v.snaps.map(s => s.key).join(',')}`)
        .join('|');
    const fingerprint = [
        familyConfigs.map(c => c.canvasId).join('|'),
        manifestFp,
        allLayers.join(','),
    ].join('§');
    const structural =
        !container.querySelector('#dynamics-deck') ||
        container.dataset.dynamicsFingerprint !== fingerprint;

    // ── Chart cards ─────────────────────────────────────────────────────
    // Families ordered before the classifier-metric sections (gradient flow,
    // expert charts, task weights), rendered straight from the registry.
    // Layer-aware families carry their own inline layer filter.
    let chartsHTML = familyConfigs
        .filter(c => c.order < 100)
        .map(c => buildDynamicsFamilyCard(c, desc, allLayers))
        .join('');

    // Classifier-driven metrics (harmonic, crystal, halo, future producers): scalar
    // charts and their non-scalar snapshots, clustered by group and ordered by
    // each group's declared group_order. New producers opt in just by tagging
    // metric_descriptions (set group_order on one chart to place the section).
    chartsHTML += buildManifestSectionsHTML(manifest, desc);

    // Families ordered after the classifier sections (e.g. halting distribution).
    chartsHTML += familyConfigs
        .filter(c => c.order >= 100)
        .map(c => buildDynamicsFamilyCard(c, desc, allLayers))
        .join('');

    // Activation curves (always rendered; placeholder if endpoint returns empty)
    chartsHTML += `
        <div style="margin-top: 2rem;">
            <div class="chart-card">
                <div class="chart-title" id="activation-forward-title">Activation Forward</div>
                <div class="chart-subtitle" id="activation-forward-subtitle">Forward curve per activation module. Line = mean across features; shaded band = 10-90 percentile spread.</div>
                <div class="chart-wrapper" style="height: 400px;">
                    <canvas id="dynamics-activation-forward"></canvas>
                </div>
                <div class="chart-legend" id="dynamics-activation-forward-legend"></div>
            </div>
        </div>

        <div style="margin-top: 2rem;">
            <div class="chart-card">
                <div class="chart-title" id="activation-backward-title">Activation Derivative</div>
                <div class="chart-subtitle">dy/dx per activation module via autograd. Line = mean across features; shaded band = 10-90 percentile spread.</div>
                <div class="chart-wrapper" style="height: 400px;">
                    <canvas id="dynamics-activation-backward"></canvas>
                </div>
                <div class="chart-legend" id="dynamics-activation-backward-legend"></div>
            </div>
        </div>
    `;

    if (structural) {
        container.dataset.dynamicsFingerprint = fingerprint;
        container.innerHTML = headerHTML + chartsHTML;

        // Stack the dynamics charts into the same card deck as the Research tab.
        // Cards are a flat sequence (each already carries its own title), so we
        // just move them into one deck; layer-aware cards carry their own filter.
        const dCards = Array.from(container.querySelectorAll('.chart-card'));
        if (dCards.length) {
            const deck = document.createElement('div');
            deck.className = 'chart-deck';
            deck.id = 'dynamics-deck';
            deck.innerHTML = '<div class="chart-deck-counter"></div>';
            const firstWrapper = dCards[0].parentElement;
            firstWrapper.parentNode.insertBefore(deck, firstWrapper);
            dCards.forEach(card => deck.appendChild(card));
            // Drop the now-empty margin-top wrappers the cards left behind.
            Array.from(container.children).forEach(ch => {
                if (ch !== deck && ch.tagName === 'DIV' && ch.children.length === 0) {
                    ch.remove();
                }
            });
            initChartDeck(deck);
        }
    } else {
        // Data-only refresh: just keep the header's point/expert counts live.
        const meta = container.querySelector('.tab-header-metadata');
        if (meta) meta.innerHTML = metaParts.join('\n');
    }

    // Layer toggles

    // Create charts after DOM is ready. Awaitable (same contract as the
    // Research render): the loader - and prewarmTab's off-screen layout -
    // hold until the deck has measured with real chart heights, so a visit
    // never triggers a visible re-layout.
    return new Promise(resolve => setTimeout(async () => {
        try {
            // Yield between mounts: a single synchronous pass over the whole
            // deck blocks input for hundreds of ms during page-load prewarm.
            for (const c of familyConfigs) {
                mountDynamicsFamily(c, dynamics);
                await new Promise(r => setTimeout(r, 0));
            }
            mountManifestCharts(manifest, dynamics);
            await new Promise(r => setTimeout(r, 0));
            mountSnapshotCharts(descriptions);
            loadActivationCurves();
            // Re-layout once charts have real heights (deck height tracks the
            // active card); activeIndex is preserved across the re-init.
            // Data-only refresh: the deck DOM is untouched, heights still valid.
            if (structural) initChartDeck('dynamics-deck');
        } catch (error) {
            console.error('[Dynamics] Chart creation failed:', error);
        } finally {
            resolve();
        }
    }, 10));
}

/**
 * Rebuild all visible charts with current layer selection
 */
function rebuildAllCharts() {
    const dynamics = state.dynamics.data?.dynamics || {};

    // Re-render the same families that were mounted initially. Layer-toggle
    // families pick up the new selection from dynamicsLayerState; the rest
    // simply refresh.
    (dynamicsLayerState.familyConfigs || []).forEach(c => mountDynamicsFamily(c, dynamics));

    // Classifier scalar metrics (independent of layer selection). Source of
    // truth is the descriptions manifest in the run payload.
    const descriptions = state.dynamics.data?.descriptions || {};
    mountManifestCharts(buildMetricManifest(descriptions), dynamics);
}

// ─── Shared chart helpers ───────────────────────────────────────────────────
// Line colors come from the shared, accent-anchored palette (chartLineColor) so the
// Research and Dynamics tabs match and re-tint with the hue toggle.

function baseChartOptions(yLabel, yType, textColor, gridColor, tooltipBg) {
    return {
        responsive: true,
        maintainAspectRatio: false,
        interaction: { intersect: false, mode: 'index' },
        parsing: false,
        normalized: true,
        plugins: {
            decimation: { enabled: true, algorithm: 'lttb', samples: 500 },
            legend: {
                display: true,
                position: 'top',
                labels: { color: textColor, usePointStyle: true, padding: 12 }
            },
            tooltip: {
                backgroundColor: tooltipBg,
                titleColor: textColor,
                bodyColor: textColor,
                borderColor: gridColor,
                borderWidth: 1,
                padding: 12
            }
        },
        scales: {
            x: {
                type: 'linear',
                title: { display: true, text: 'Training Step', color: textColor },
                ticks: { color: textColor },
                grid: { color: gridColor }
            },
            y: {
                type: yType,
                title: { display: true, text: yLabel, color: textColor },
                ticks: {
                    color: textColor,
                    callback: yType === 'logarithmic' ? formatAxisTick : undefined
                },
                grid: { color: gridColor }
            }
        }
    };
}

function makeLineDataset(label, data, color) {
    return {
        label,
        data,
        borderColor: color,
        backgroundColor: color + '20',
        borderWidth: 2,
        pointRadius: 0,
        pointHoverRadius: 5,
        tension: 0.3,
        fill: false
    };
}

function renderChart(canvasId, datasets, yLabel, yType) {
    const ctx = document.getElementById(canvasId);
    if (!ctx) return;

    const { textColor, gridColor, tooltipBg } = getThemeColors();
    const options = baseChartOptions(yLabel, yType, textColor, gridColor, tooltipBg);
    // Defer legend rendering to the scrollable HTML legend so clicks don't
    // block on a Chart.js redraw and Show/Hide-all is available.
    options.plugins.legend.display = false;

    const chart = upsertChart(dynamicsCharts[canvasId], ctx, {
        type: 'line',
        data: { datasets },
        options
    });
    dynamicsCharts[canvasId] = chart;

    renderScrollableLegend(`${canvasId}-legend`, chart);
}

// ─── Universal charts ───────────────────────────────────────────────────────

/**
 * Gradient Flow: per-layer gradient norms (log scale)
 */
function createLayerGradNormsChart(canvasId, dynamics, layers) {
    const steps = dynamics.steps || [];
    const datasets = [];

    layers.forEach(layer => {
        const key = `layer_${layer}_grad_norm`;
        if (!dynamics[key]) return;

        const values = dynamics[key];
        const data = steps.map((step, idx) => ({
            x: step, y: values[idx]
        })).filter(p => p.y !== null && p.y !== undefined);

        const color = chartLineColor(layer);
        datasets.push(makeLineDataset(`L${layer}`, data, color));
    });

    renderChart(canvasId, datasets, 'Gradient Norm (L2, Log Scale)', 'logarithmic');
}

/**
 * Update-to-Weight Ratio: per-layer (log scale)
 */
function createLayerUpdateRatioChart(canvasId, dynamics, layers) {
    const steps = dynamics.steps || [];
    const datasets = [];

    layers.forEach(layer => {
        const key = `layer_${layer}_update_ratio`;
        if (!dynamics[key]) return;

        const values = dynamics[key];
        const data = steps.map((step, idx) => ({
            x: step, y: values[idx]
        })).filter(p => p.y !== null && p.y !== undefined);

        const color = chartLineColor(layer);
        datasets.push(makeLineDataset(`L${layer}`, data, color));
    });

    renderChart(canvasId, datasets, 'Update Ratio (Log Scale)', 'logarithmic');
}

// ─── Task weights (conditional) ─────────────────────────────────────────────

/**
 * Task Loss Weights: per-task scalar weights over time.
 * Keys arrive as `task_weight_<name>` (e.g. task_weight_pretrain).
 */
function createTaskWeightsChart(canvasId, dynamics, keys) {
    const steps = dynamics.steps || [];
    const datasets = [];

    keys.forEach((key, idx) => {
        const values = dynamics[key];
        if (!values) return;

        const data = steps.map((step, i) => ({
            x: step, y: values[i]
        })).filter(p => p.y !== null && p.y !== undefined);

        const label = key.replace(/^task_weight_/, '');
        const color = chartLineColor(idx);
        datasets.push(makeLineDataset(label, data, color));
    });

    renderChart(canvasId, datasets, 'Effective Weight', 'linear');
}

/**
 * Sequence-length curriculum mix: one line per multiplier (×1, ×2, ...)
 * tracing its learned sampling probability over training. Same shape as the
 * task-weights chart; the lines sum to ~1 (a distribution over lengths).
 */
function createSeqMixChart(canvasId, dynamics, keys) {
    const steps = dynamics.steps || [];
    const datasets = [];

    keys.forEach((key, idx) => {
        const values = dynamics[key];
        if (!values) return;

        const data = steps.map((step, i) => ({
            x: step, y: values[i]
        })).filter(p => p.y !== null && p.y !== undefined);

        const label = key.replace(/^seq_prob_x/, '×');  // seq_prob_x4 -> ×4
        const color = chartLineColor(idx);
        datasets.push(makeLineDataset(label, data, color));
    });

    renderChart(canvasId, datasets, 'Sampling Probability', 'linear');
}

// ─── Harmonic classifier diagnostics (conditional) ───────────────────────────

/**
 * Generic 2D heatmap renderer for non-scalar snapshots.
 *
 * Payload contract: ``data.grid`` is a 2D array (rows x cols of numbers),
 * ``data.max_count`` sets the color-scale ceiling. Optional fields:
 * ``x_range``, ``y_range`` for axis-range labels.
 *
 * Snapshot options (from the description's ``snapshot`` hint): ``color_scale``
 * is ``'linear'`` (default) or ``'log'`` - log is right for heavy-tailed
 * distributions like PCA density counts.
 */
function renderHeatmap2D(canvas, data, options = {}) {
    const grid = data.grid;
    if (!Array.isArray(grid) || grid.length === 0) return;
    const rows = grid.length;
    const cols = Array.isArray(grid[0]) ? grid[0].length : 0;
    if (cols === 0) return;

    const peak = data.max_count || 1.0;
    const scaleFn = options.color_scale === 'log' ? (v) => Math.log1p(Math.max(0, v)) : (v) => Math.max(0, v);
    const peakScaled = Math.max(scaleFn(peak), 1e-12);

    const wrapper = canvas.parentElement;
    const w = wrapper.clientWidth;
    const h = wrapper.clientHeight;
    canvas.width = w;
    canvas.height = h;

    const ctx = canvas.getContext('2d');
    ctx.imageSmoothingEnabled = false;

    // Render at native grid resolution offscreen, then scale to fill.
    const off = document.createElement('canvas');
    off.width = cols;
    off.height = rows;
    const offCtx = off.getContext('2d');
    const img = offCtx.createImageData(cols, rows);

    for (let i = 0; i < rows; i++) {
        const row = grid[i];
        // Bottom origin: grid row 0 (the y_range low end - e.g. the lowest
        // temporal frequency of the harmonic spectrum) renders at the BOTTOM,
        // matching the paper's matplotlib figures (origin="lower" in
        // praxis/pillars/spectrum.py and geometries.py) and the rotated
        // "lo .. hi" y-axis label, which reads upward.
        const imgRow = rows - 1 - i;
        for (let j = 0; j < cols; j++) {
            const v = scaleFn(row[j]) / peakScaled;
            const [r, g, b] = sampleColormap('praxis_heat', v);
            const idx = (imgRow * cols + j) * 4;
            img.data[idx] = r;
            img.data[idx + 1] = g;
            img.data[idx + 2] = b;
            img.data[idx + 3] = 255;
        }
    }
    offCtx.putImageData(img, 0, 0);

    const { textColor, gridColor } = getThemeColors();
    ctx.fillStyle = gridColor;
    ctx.fillRect(0, 0, w, h);

    const ml = 60, mb = 30, mt = 8, mr = 16;
    const drawW = Math.max(1, w - ml - mr);
    const drawH = Math.max(1, h - mt - mb);
    ctx.drawImage(off, ml, mt, drawW, drawH);

    ctx.fillStyle = textColor;
    ctx.font = '12px sans-serif';
    ctx.textAlign = 'center';

    const xLabel = formatAxisRange(data.x_range, cols);
    const yLabel = formatAxisRange(data.y_range, rows);
    ctx.fillText(xLabel, ml + drawW / 2, h - 8);
    ctx.save();
    ctx.translate(16, mt + drawH / 2);
    ctx.rotate(-Math.PI / 2);
    ctx.fillText(yLabel, 0, 0);
    ctx.restore();

    ctx.textAlign = 'right';
    const peakPart = formatAxisTick(peak);
    const peakLabel = options.color_scale === 'log' ? `log peak ${peakPart}` : `peak ${peakPart}`;
    ctx.fillText(peakLabel, w - 4, mt + 12);
}

function formatAxisRange(range, fallback) {
    if (Array.isArray(range) && range.length === 2) {
        const lo = range[0], hi = range[1];
        const fmt = (v) => Number.isInteger(v) ? String(v) : v.toFixed(2);
        return `${fmt(lo)} .. ${fmt(hi)}`;
    }
    return `1..${fallback}`;
}

/** Apply an alpha to a hex/rgb/hsl color string for canvas strokes. */
function withAlpha(color, a) {
    color = (color || '').trim();
    if (color.startsWith('#')) {
        let h = color.slice(1);
        if (h.length === 3) h = h.split('').map(c => c + c).join('');
        const n = parseInt(h, 16);
        return `rgba(${(n >> 16) & 255}, ${(n >> 8) & 255}, ${n & 255}, ${a})`;
    }
    if (color.startsWith('hsl(')) return color.replace(')', ` / ${a})`);
    if (color.startsWith('rgb(')) return color.replace('rgb(', 'rgba(').replace(')', `, ${a})`);
    return color;
}

// Resolve the brand accent to a concrete rgb() via a throwaway probe. The probe
// append + getComputedStyle + remove forces a synchronous style/layout flush, so
// cache the result module-wide keyed by theme: the 5+ snapshot canvases each
// re-resolve on a theme flip, but now share one probe instead of mutating
// document.body once per canvas. Callers already only ask on a theme change.
let _accentCache = { theme: null, color: 'rgb(26, 161, 121)' };
function readAccentColor() {
    if (_accentCache.theme === state.theme) return _accentCache.color;
    const probe = document.createElement('span');
    probe.style.cssText = 'color: var(--accent); display: none;';
    document.body.appendChild(probe);
    const c = getComputedStyle(probe).color;
    probe.remove();
    _accentCache = { theme: state.theme, color: c || 'rgb(26, 161, 121)' };
    return _accentCache.color;
}

/**
 * Harmonic spiral renderer: the real signal behind the old fake "correlation"
 * animation. The classifier sends the field's top-2 PCA cross-section (x, y) with
 * position as the third axis (z), so the periodic loop unrolls into a rising
 * spiral; ``band`` is the energy left outside the plane, drawn as ribbon width
 * projected radially ("planes from the center"). The only motion is real - a
 * tracer climbing the sequence plus a slow camera spin for depth. No spinning
 * scaffolding, no per-frame model calls.
 */
// Whether a snapshot canvas should skip its draw this frame and just idle-poll.
// True when:
//   - the Dynamics tab isn't the visible one (its canvases stay in the DOM as
//     display:none, so isConnected alone never stopped them - this was the main
//     source of heavy 3D loops burning the main thread behind OTHER tabs),
//   - the page is backgrounded, or a tab slide is compositing (yield to it),
//   - the card is a non-active card stacked behind the head in a deck (occluded).
// Standalone cards - not inside a deck - animate whenever Dynamics is on screen.
function deckCardParked(canvas) {
    if (state.currentTab !== 'dynamics' || document.hidden || window.__animPaused) return true;
    const card = canvas.closest('.chart-card');
    if (!card || !card.closest('.chart-deck')) return false;
    return !card.classList.contains('deck-active');
}

/**
 * Animation clock shared by every spinning snapshot card, in frames at the
 * card's nominal rate, read from wall time. A card is rebuilt from scratch
 * whenever a new snapshot arrives; a counter local to the render restarted
 * every spin at angle zero (the visible "reset"). Wall time keeps each angle
 * continuous across rebuilds, and the speed no longer depends on the display's
 * refresh rate.
 */
function spinFrame(fps = 60) {
    return performance.now() * fps / 1000;
}

function renderHarmonicSpiral(canvas, data) {
    if (canvas._harmonicRAF) cancelAnimationFrame(canvas._harmonicRAF);
    const path = Array.isArray(data.path) ? data.path : [];
    const band = Array.isArray(data.band) ? data.band : [];
    if (path.length < 2) return;

    const ctx = canvas.getContext('2d');
    const TILT = 26 * Math.PI / 180;  // camera elevation
    const HEIGHT = 2.4;               // tower height in world units
    const BAND_GAIN = 0.6;
    const PERIOD = 720;               // frames for the tracer to climb once
    let cachedTheme = null, accent = 'rgb(26, 161, 121)';

    const draw = () => {
        if (!canvas.isConnected) { canvas._harmonicRAF = null; return; }
        if (deckCardParked(canvas)) { canvas._harmonicRAF = requestAnimationFrame(draw); return; }
        if (cachedTheme !== state.theme) { cachedTheme = state.theme; accent = readAccentColor(); }

        const wrapper = canvas.parentElement;
        const w = wrapper.clientWidth, h = wrapper.clientHeight;
        if (w < 2 || h < 2) { canvas._harmonicRAF = requestAnimationFrame(draw); return; }
        if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; }

        const { textColor, gridColor } = getThemeColors();
        ctx.clearRect(0, 0, w, h);
        ctx.fillStyle = gridColor;
        ctx.fillRect(0, 0, w, h);

        const cx = w / 2, cy = h / 2;
        const scale = Math.min(w, h) * 0.30;
        const frame = spinFrame();
        const cosA = Math.cos(frame * 0.005), sinA = Math.sin(frame * 0.005);  // slow spin
        const cosE = Math.cos(TILT), sinE = Math.sin(TILT);

        // Spin about the vertical (z) axis, tilt toward the viewer, project.
        const project = (x, y, z01) => {
            const Z = (z01 - 0.5) * HEIGHT;
            const Xs = x * cosA - y * sinA;
            const Ys = x * sinA + y * cosA;
            return {
                sx: cx + Xs * scale,
                sy: cy - (Z * cosE - Ys * sinE) * scale,
                depth: Ys * cosE + Z * sinE,
            };
        };

        // Build ribbon quads (radial offset) and spine segments, depth-sorted.
        const prims = [];
        let prev = null;
        for (let i = 0; i < path.length; i++) {
            const [x, y, z] = path[i];
            const r = Math.hypot(x, y) || 1e-6;
            const wdt = (band[i] || 0) * BAND_GAIN;
            const center = project(x, y, z);
            const cur = {
                center,
                outer: project(x + (x / r) * wdt, y + (y / r) * wdt, z),
                inner: project(x - (x / r) * wdt, y - (y / r) * wdt, z),
            };
            if (prev) {
                prims.push({
                    type: 'quad', depth: (prev.center.depth + center.depth) / 2,
                    pts: [prev.inner, prev.outer, cur.outer, cur.inner],
                });
                prims.push({
                    type: 'spine', depth: (prev.center.depth + center.depth) / 2,
                    a: prev.center, b: center,
                });
            }
            prev = cur;
        }
        let dmin = Infinity, dmax = -Infinity;
        for (const p of prims) { if (p.depth < dmin) dmin = p.depth; if (p.depth > dmax) dmax = p.depth; }
        const drange = (dmax - dmin) || 1;
        prims.sort((p, q) => p.depth - q.depth);  // painter's algorithm: far first

        for (const p of prims) {
            const near = (p.depth - dmin) / drange;  // 0 far .. 1 near
            if (p.type === 'quad') {
                ctx.beginPath();
                ctx.moveTo(p.pts[0].sx, p.pts[0].sy);
                for (let k = 1; k < 4; k++) ctx.lineTo(p.pts[k].sx, p.pts[k].sy);
                ctx.closePath();
                ctx.fillStyle = withAlpha(accent, 0.08 + 0.24 * near);
                ctx.fill();
            } else {
                ctx.beginPath();
                ctx.moveTo(p.a.sx, p.a.sy);
                ctx.lineTo(p.b.sx, p.b.sy);
                ctx.strokeStyle = withAlpha(accent, 0.4 + 0.5 * near);
                ctx.lineWidth = 1.5;
                ctx.stroke();
            }
        }

        // Tracer climbing the sequence axis.
        const ti = Math.min(path.length - 1, Math.floor(((frame % PERIOD) / PERIOD) * path.length));
        const tp = project(path[ti][0], path[ti][1], path[ti][2]);
        ctx.beginPath();
        ctx.arc(tp.sx, tp.sy, 4, 0, 2 * Math.PI);
        ctx.fillStyle = accent;
        ctx.shadowColor = accent;
        ctx.shadowBlur = 12;
        ctx.fill();
        ctx.shadowBlur = 0;

        const pr = data.participation_ratio;
        if (typeof pr === 'number') {
            ctx.fillStyle = textColor;
            ctx.font = '12px sans-serif';
            ctx.textAlign = 'right';
            ctx.fillText(`eff. dim ${pr.toFixed(1)} · band = spread off-plane`, w - 6, 16);
        }

        canvas._harmonicRAF = requestAnimationFrame(draw);
    };

    canvas._harmonicRAF = requestAnimationFrame(draw);
}

/**
 * Harmonic epicycle renderer: a second lens on the field. The classifier sends the
 * top-2 PCA loop plus its dominant Fourier modes; we redraw it as nested
 * rotating vectors whose tip traces the curve. The spinning arms are generic
 * Fourier scaffolding (true of any closed curve); the loop shape and the arm
 * lengths are the real per-model signal. Pure client-side off a cached seed.
 */
function renderHarmonicCurve(canvas, data) {
    if (canvas._harmonicRAF) cancelAnimationFrame(canvas._harmonicRAF);
    const modes = Array.isArray(data.modes) ? data.modes : [];
    const points = Array.isArray(data.points) ? data.points : [];
    if (!points.length && !modes.length) return;

    const ctx = canvas.getContext('2d');
    const PERIOD = 600; // frames per full sweep (~10s at 60fps)
    let cachedTheme = null, accent = 'rgb(26, 161, 121)';

    const draw = () => {
        const frame = spinFrame();
        if (!canvas.isConnected) { canvas._harmonicRAF = null; return; }
        if (deckCardParked(canvas)) { canvas._harmonicRAF = requestAnimationFrame(draw); return; }
        if (cachedTheme !== state.theme) {
            cachedTheme = state.theme;
            accent = readAccentColor();
        }

        const wrapper = canvas.parentElement;
        const w = wrapper.clientWidth;
        const h = wrapper.clientHeight;
        if (w < 2 || h < 2) { canvas._harmonicRAF = requestAnimationFrame(draw); return; }
        if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; }

        const { textColor, gridColor } = getThemeColors();
        ctx.clearRect(0, 0, w, h);
        ctx.fillStyle = gridColor;
        ctx.fillRect(0, 0, w, h);

        const cx = w / 2, cy = h / 2;
        const scale = Math.min(w, h) * 0.4;
        const tau = (frame % PERIOD) / PERIOD;

        // Faint full closed curve for context.
        if (points.length) {
            ctx.beginPath();
            points.forEach((p, i) => {
                const X = cx + p[0] * scale, Y = cy - p[1] * scale;
                i === 0 ? ctx.moveTo(X, Y) : ctx.lineTo(X, Y);
            });
            ctx.closePath();
            ctx.strokeStyle = withAlpha(accent, 0.18);
            ctx.lineWidth = 1;
            ctx.stroke();
        }

        // Epicycle scaffolding: nested rotating vectors at the current phase.
        let px = cx, py = cy;
        for (const m of modes) {
            const ang = 2 * Math.PI * m.f * tau;
            const c = Math.cos(ang), s = Math.sin(ang);
            const dx = m.re * c - m.im * s;
            const dy = m.re * s + m.im * c;
            const nx = px + dx * scale, ny = py - dy * scale;
            const r = Math.hypot(dx, dy) * scale;
            if (r > 1.5) {
                ctx.beginPath();
                ctx.arc(px, py, r, 0, 2 * Math.PI);
                ctx.strokeStyle = withAlpha(textColor, 0.08);
                ctx.lineWidth = 1;
                ctx.stroke();
                ctx.beginPath();
                ctx.moveTo(px, py);
                ctx.lineTo(nx, ny);
                ctx.strokeStyle = withAlpha(textColor, 0.22);
                ctx.stroke();
            }
            px = nx; py = ny;
        }

        // Bright arc traced so far this sweep.
        if (points.length) {
            const upto = Math.max(1, Math.floor(tau * points.length));
            ctx.beginPath();
            for (let i = 0; i <= upto; i++) {
                const X = cx + points[i][0] * scale, Y = cy - points[i][1] * scale;
                i === 0 ? ctx.moveTo(X, Y) : ctx.lineTo(X, Y);
            }
            ctx.strokeStyle = accent;
            ctx.lineWidth = 2;
            ctx.stroke();
        }

        // Glowing tip at the end of the epicycle chain.
        ctx.beginPath();
        ctx.arc(px, py, 3.5, 0, 2 * Math.PI);
        ctx.fillStyle = accent;
        ctx.shadowColor = accent;
        ctx.shadowBlur = 12;
        ctx.fill();
        ctx.shadowBlur = 0;

        const pr = data.participation_ratio;
        if (typeof pr === 'number') {
            ctx.fillStyle = textColor;
            ctx.font = '12px sans-serif';
            ctx.textAlign = 'right';
            ctx.fillText(`eff. dim ${pr.toFixed(1)} · ${modes.length} modes`, w - 6, 16);
        }

        canvas._harmonicRAF = requestAnimationFrame(draw);
    };

    canvas._harmonicRAF = requestAnimationFrame(draw);
}

/**
 * Field traces renderer: the time-domain view. The classifier sends b(t, d) sampled
 * over one period as per-feature lines; we overlay them (hue ramped around the
 * brand accent) so the harmonics' interference reads as a moiré. Static data,
 * so it draws once - the tick loop only re-renders on resize or theme change.
 */
function renderFieldTraces(canvas, data) {
    if (canvas._harmonicRAF) cancelAnimationFrame(canvas._harmonicRAF);
    const traces = Array.isArray(data.traces) ? data.traces : [];
    const nFeat = traces.length;
    const nTime = nFeat ? traces[0].length : 0;
    if (nTime < 2) return;

    const ctx = canvas.getContext('2d');
    let lastW = 0, lastH = 0, lastTheme = null;

    const render = (w, h) => {
        const { textColor, gridColor } = getThemeColors();
        const baseHue = parseFloat(getComputedStyle(document.documentElement).getPropertyValue('--accent-hue')) || 161;
        ctx.clearRect(0, 0, w, h);
        ctx.fillStyle = gridColor;
        ctx.fillRect(0, 0, w, h);

        const ml = 8, mr = 8, mt = 8, mb = 8;
        const drawW = w - ml - mr, drawH = h - mt - mb;
        const midY = mt + drawH / 2, amp = (drawH / 2) * 0.92;
        const denom = nFeat - 1 || 1;
        const xAt = (j) => ml + (j / (nTime - 1)) * drawW;
        const yAt = (v) => midY - v * amp;

        for (let i = 0; i < nFeat; i++) {
            const tr = traces[i];
            ctx.beginPath();
            for (let j = 0; j < nTime; j++) {
                const X = xAt(j), Y = yAt(tr[j]);
                j === 0 ? ctx.moveTo(X, Y) : ctx.lineTo(X, Y);
            }
            ctx.strokeStyle = `hsla(${baseHue - 70 + (i / denom) * 140}, 60%, 55%, 0.4)`;
            ctx.lineWidth = 1;
            ctx.stroke();
        }

        ctx.fillStyle = textColor;
        ctx.font = '12px sans-serif';
        ctx.textAlign = 'right';
        ctx.fillText(`${nFeat} features · b(t,d) over one period`, w - 6, 16);
    };

    const tick = () => {
        if (!canvas.isConnected) { canvas._harmonicRAF = null; return; }
        if (deckCardParked(canvas)) { canvas._harmonicRAF = requestAnimationFrame(tick); return; }
        const wrapper = canvas.parentElement;
        const w = wrapper.clientWidth, h = wrapper.clientHeight;
        if (w >= 2 && h >= 2 && (w !== lastW || h !== lastH || state.theme !== lastTheme)) {
            lastW = w; lastH = h; lastTheme = state.theme;
            if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; }
            render(w, h);
        }
        canvas._harmonicRAF = requestAnimationFrame(tick);
    };
    canvas._harmonicRAF = requestAnimationFrame(tick);
}

/**
 * Diverging correlation-matrix renderer. Grid values are cosine similarities
 * in [-1, 1]: blue = positive, red = negative, white = zero. Blue reads as
 * "together" and red as "opposed", which is the way round people expect a
 * correlation matrix. Static; only re-renders on resize or theme change.
 */
function renderCorrMatrix(canvas, data) {
    if (canvas._harmonicRAF) cancelAnimationFrame(canvas._harmonicRAF);
    const grid = data.grid;
    if (!Array.isArray(grid) || grid.length === 0) return;
    const rows = grid.length;
    const cols = Array.isArray(grid[0]) ? grid[0].length : 0;
    if (cols === 0) return;

    const ctx = canvas.getContext('2d');
    let lastW = 0, lastH = 0, lastTheme = null;

    // White-centered diverging map: -1 red, 0 white, +1 blue.
    const diverge = (v) => {
        const a = Math.min(1, Math.abs(v)) * 0.75;
        const lo = Math.round(255 * (1 - a));
        return v >= 0 ? [lo, lo, 255] : [255, lo, lo];
    };

    const render = (w, h) => {
        const off = document.createElement('canvas');
        off.width = cols; off.height = rows;
        const offCtx = off.getContext('2d');
        const img = offCtx.createImageData(cols, rows);
        for (let i = 0; i < rows; i++) {
            for (let j = 0; j < cols; j++) {
                const [r, g, b] = diverge(grid[i][j]);
                const idx = (i * cols + j) * 4;
                img.data[idx] = r; img.data[idx + 1] = g; img.data[idx + 2] = b; img.data[idx + 3] = 255;
            }
        }
        offCtx.putImageData(img, 0, 0);

        const { textColor, gridColor } = getThemeColors();
        ctx.fillStyle = gridColor;
        ctx.fillRect(0, 0, w, h);
        ctx.imageSmoothingEnabled = false;
        const ml = 50, mb = 28, mt = 8, mr = 12;
        const drawW = Math.max(1, w - ml - mr), drawH = Math.max(1, h - mt - mb);
        ctx.drawImage(off, ml, mt, drawW, drawH);

        ctx.fillStyle = textColor;
        ctx.font = '12px sans-serif';
        ctx.textAlign = 'center';
        ctx.fillText(`feature j (1..${cols})`, ml + drawW / 2, h - 8);
        ctx.save();
        ctx.translate(16, mt + drawH / 2);
        ctx.rotate(-Math.PI / 2);
        ctx.fillText(`feature i (1..${rows})`, 0, 0);
        ctx.restore();
    };

    const tick = () => {
        if (!canvas.isConnected) { canvas._harmonicRAF = null; return; }
        if (deckCardParked(canvas)) { canvas._harmonicRAF = requestAnimationFrame(tick); return; }
        const wrapper = canvas.parentElement;
        const w = wrapper.clientWidth, h = wrapper.clientHeight;
        if (w >= 2 && h >= 2 && (w !== lastW || h !== lastH || state.theme !== lastTheme)) {
            lastW = w; lastH = h; lastTheme = state.theme;
            if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; }
            render(w, h);
        }
        canvas._harmonicRAF = requestAnimationFrame(tick);
    };
    canvas._harmonicRAF = requestAnimationFrame(tick);
}

/** 2D convex hull (monotone chain) of {x, y} points - a block's silhouette. */
function convexHull2D(pts) {
    const p = pts.slice().sort((a, b) => a.x - b.x || a.y - b.y);
    if (p.length < 3) return p;
    const cross = (o, a, b) => (a.x - o.x) * (b.y - o.y) - (a.y - o.y) * (b.x - o.x);
    const lower = [];
    for (const q of p) {
        while (lower.length >= 2 && cross(lower[lower.length - 2], lower[lower.length - 1], q) <= 0) lower.pop();
        lower.push(q);
    }
    const upper = [];
    for (let i = p.length - 1; i >= 0; i--) {
        const q = p[i];
        while (upper.length >= 2 && cross(upper[upper.length - 2], upper[upper.length - 1], q) <= 0) upper.pop();
        upper.push(q);
    }
    lower.pop(); upper.pop();
    return lower.concat(upper);
}

/**
 * Harmonic staircase renderer: the frequency-domain sibling of the spiral. The
 * classifier sends one block per harmonic (amplitude + Weyl phase); we stack them by
 * energy rank, fan them around a column by phase, size them by amplitude, and
 * draw shaded 3D boxes. A faint silhouette under each block keeps it from
 * blinking out edge-on. Slow camera spin for depth; no fake data motion.
 */
function renderHarmonicStaircase(canvas, data) {
    if (canvas._harmonicRAF) cancelAnimationFrame(canvas._harmonicRAF);
    const steps = Array.isArray(data.steps) ? data.steps : [];
    if (!steps.length) return;

    const ctx = canvas.getContext('2d');
    const TILT = 24 * Math.PI / 180, HEIGHT = 2.4;
    const LIGHT = [0.4, -0.4, 0.82];
    const n = steps.length;
    let cachedTheme = null, accent = [26, 161, 121];
    const parseRGB = (s) => { const m = (s || '').match(/\d+/g); return m ? [+m[0], +m[1], +m[2]] : [26, 161, 121]; };

    const draw = () => {
        const frame = spinFrame();
        if (!canvas.isConnected) { canvas._harmonicRAF = null; return; }
        if (deckCardParked(canvas)) { canvas._harmonicRAF = requestAnimationFrame(draw); return; }
        if (cachedTheme !== state.theme) { cachedTheme = state.theme; accent = parseRGB(readAccentColor()); }

        const wrapper = canvas.parentElement;
        const w = wrapper.clientWidth, h = wrapper.clientHeight;
        if (w < 2 || h < 2) { canvas._harmonicRAF = requestAnimationFrame(draw); return; }
        if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; }

        const { textColor, gridColor } = getThemeColors();
        ctx.clearRect(0, 0, w, h);
        ctx.fillStyle = gridColor;
        ctx.fillRect(0, 0, w, h);

        const cx = w / 2, cy = h / 2, scale = Math.min(w, h) * 0.22;
        const cosA = Math.cos(frame * 0.0022), sinA = Math.sin(frame * 0.0022);
        const cosE = Math.cos(TILT), sinE = Math.sin(TILT);
        const project = (x, y, z) => {
            const Xs = x * cosA - y * sinA, Ys = x * sinA + y * cosA;
            return { sx: cx + Xs * scale, sy: cy - (z * cosE - Ys * sinE) * scale, depth: Ys * cosE + z * sinE, wx: Xs, wy: Ys, wz: z };
        };

        const faces = [];
        for (let i = 0; i < n; i++) {
            const s = steps[i];
            const a = Math.max(0, Math.min(1, s.a));
            const fnorm = Math.max(0, Math.min(1, s.fnorm || 0));
            const wz = (n > 1 ? i / (n - 1) : 0.5) * HEIGHT - HEIGHT / 2;
            // Position around the column by phase; radius spread by frequency
            // (a real per-plank value), with a base so nothing piles at center.
            const ang = s.phase, rad = 0.8 + 1.2 * fnorm;
            const ccx = rad * Math.cos(ang), ccy = rad * Math.sin(ang);
            // Long 2x4 plank: length dominates; width by amplitude, thickness by
            // frequency (low freq = thicker). Oriented along its frequency dir.
            const L = 0.5 + 0.25 * a;
            const hx = L / 2, hy = L * (0.08 + 0.06 * a), hz = L * (0.04 + 0.05 * (1 - fnorm));
            const alpha = s.yaw;
            const ca = Math.cos(alpha), sa = Math.sin(alpha);
            const corners = [];
            for (const sz of [-hz, hz])
                for (const sy of [-hy, hy])
                    for (const sx of [-hx, hx]) {
                        const lx = sx * ca - sy * sa, ly = sx * sa + sy * ca;
                        corners.push(project(ccx + lx, ccy + ly, wz + sz));
                    }
            let bx = 0, by = 0, bz = 0;  // block center (post-spin) for outward test
            for (const c of corners) { bx += c.wx; by += c.wy; bz += c.wz; }
            bx /= 8; by /= 8; bz /= 8;
            // Faint silhouette so the plank never blinks out when seen edge-on.
            faces.push({ type: 'hull', depth: by * cosE + bz * sinE, hull: convexHull2D(corners.map(c => ({ x: c.sx, y: c.sy }))) });
            const C = (ix, iy, iz) => corners[iz * 4 + iy * 2 + ix];
            const facedefs = [
                [[0,0,1],[1,0,1],[1,1,1],[0,1,1]], [[0,0,0],[0,1,0],[1,1,0],[1,0,0]],
                [[0,0,0],[1,0,0],[1,0,1],[0,0,1]], [[0,1,0],[0,1,1],[1,1,1],[1,1,0]],
                [[0,0,0],[0,0,1],[0,1,1],[0,1,0]], [[1,0,0],[1,1,0],[1,1,1],[1,0,1]],
            ];
            for (const fd of facedefs) {
                const p = fd.map(([ix, iy, iz]) => C(ix, iy, iz));
                const e1 = [p[1].wx - p[0].wx, p[1].wy - p[0].wy, p[1].wz - p[0].wz];
                const e2 = [p[2].wx - p[0].wx, p[2].wy - p[0].wy, p[2].wz - p[0].wz];
                let nx = e1[1]*e2[2]-e1[2]*e2[1], ny = e1[2]*e2[0]-e1[0]*e2[2], nz = e1[0]*e2[1]-e1[1]*e2[0];
                const nl = Math.hypot(nx, ny, nz) || 1;
                nx /= nl; ny /= nl; nz /= nl;
                // orient normal outward, then cull faces pointing away from camera
                const fcx = (p[0].wx+p[1].wx+p[2].wx+p[3].wx)/4;
                const fcy = (p[0].wy+p[1].wy+p[2].wy+p[3].wy)/4;
                const fcz = (p[0].wz+p[1].wz+p[2].wz+p[3].wz)/4;
                if (nx*(fcx-bx) + ny*(fcy-by) + nz*(fcz-bz) < 0) { nx = -nx; ny = -ny; nz = -nz; }
                if (ny*cosE + nz*sinE <= 0) continue;  // back-face: camera views along (0, cosE, sinE)
                const ndl = Math.max(0, nx*LIGHT[0]+ny*LIGHT[1]+nz*LIGHT[2]);
                faces.push({ type: 'face', p, bright: 0.42 + 0.58 * ndl, depth: (p[0].depth+p[1].depth+p[2].depth+p[3].depth)/4 });
            }
        }
        faces.sort((u, v) => u.depth - v.depth);  // painter's: far first

        // central column behind the blocks
        const c0 = project(0, 0, -HEIGHT/2), c1 = project(0, 0, HEIGHT/2);
        ctx.strokeStyle = withAlpha(textColor, 0.15);
        ctx.lineWidth = 1;
        ctx.beginPath(); ctx.moveTo(c0.sx, c0.sy); ctx.lineTo(c1.sx, c1.sy); ctx.stroke();

        for (const f of faces) {
            if (f.type === 'hull') {
                if (f.hull.length < 2) continue;
                ctx.beginPath();
                ctx.moveTo(f.hull[0].x, f.hull[0].y);
                for (let k = 1; k < f.hull.length; k++) ctx.lineTo(f.hull[k].x, f.hull[k].y);
                ctx.closePath();
                ctx.fillStyle = withAlpha(`rgb(${accent[0]}, ${accent[1]}, ${accent[2]})`, 0.1);
                ctx.fill();
                continue;
            }
            ctx.beginPath();
            ctx.moveTo(f.p[0].sx, f.p[0].sy);
            for (let k = 1; k < 4; k++) ctx.lineTo(f.p[k].sx, f.p[k].sy);
            ctx.closePath();
            const b = f.bright;
            ctx.fillStyle = `rgb(${Math.round(accent[0]*b)}, ${Math.round(accent[1]*b)}, ${Math.round(accent[2]*b)})`;
            ctx.fill();
            ctx.strokeStyle = withAlpha(textColor, 0.12);
            ctx.lineWidth = 0.5;
            ctx.stroke();
        }

        ctx.fillStyle = textColor;
        ctx.font = '12px sans-serif';
        ctx.textAlign = 'right';
        ctx.fillText(`${n} harmonics · height = energy, angle = phase, plank = frequency`, w - 6, 16);

        canvas._harmonicRAF = requestAnimationFrame(draw);
    };
    canvas._harmonicRAF = requestAnimationFrame(draw);
}

/**
 * Bias/variance strands: a fan of feature-particles falling from flat into a
 * corkscrew. The bias end (z=0, drawn on top) is flat by construction - every
 * feature on one line, placed by its static-field energy, because a static
 * field has no second dimension to spread into. The variance end (z=1, drawn
 * below) is a ring: radius = that feature's input-conditional energy, angle =
 * its field phase, twisted on the way down. So shape and hue say the same
 * thing - a pure-bias field is a tight blue fan converging on the axis, and
 * learned variance is the fan spilling open into a red spiral. Endpoints are
 * measured; the morph between them is interpolation.
 */
function renderHarmonicStrands(canvas, data) {
    if (canvas._strandsRAF) cancelAnimationFrame(canvas._strandsRAF);
    const angle = data.angle || [], bias = data.bias_energy || [], vr = data.var_energy || [];
    const N = Math.min(angle.length, bias.length, vr.length);
    if (N < 2) return;

    const ctx = canvas.getContext('2d');
    // TWIST is negative so the strands wind against the scene's rotation
    // (frame * 0.005, counter-clockwise): the spiral then reads as trailing
    // behind the turn instead of unwinding into it.
    const TILT = 26 * Math.PI / 180, HEIGHT = 2.4, STEPS = 28, TWIST = -Math.PI * 1.25;
    const SAMP = STEPS + 1, cosE = Math.cos(TILT), sinE = Math.sin(TILT);

    // Precompute ONCE: per-feature color along the diverging bias/variance
    // spectrum (t = variance/(bias+variance); blue = pure bias, red = pure
    // variance), and the frame-independent 3D strand geometry. The hot loop then
    // only rotates+projects these flat buffers - no trig, no allocation per frame.
    // First pass: peak energy on either axis (geometry scale - so a bias-free
    // "pure" arm still spans the geometry) and the heaviest per-feature
    // variance share (color reference).
    let bmax = 1e-6, tmax = 0;
    for (let i = 0; i < N; i++) {
        const b = Math.max(bias[i], 0), v = Math.max(vr[i], 0);
        bmax = Math.max(bmax, b, v);
        if (b + v > 1e-9) tmax = Math.max(tmax, v / (b + v));
    }
    // Color reference: the field's heaviest per-feature variance, floored so a
    // near-zero-variance field stays blue (we don't amplify noise to red). When
    // variance IS present, each strand's tip color is its variance share RELATIVE
    // to that heaviest feature - so per-feature specialization shows even when the
    // absolute field fraction is small (the absolute % is the readout up top).
    const tref = Math.max(tmax, 0.04);
    // Geometry and hue say the same thing, so the shape reads without the legend:
    // the BIAS end (z=0, blue, on top) is a flat fan - every feature on one line,
    // placed by its static-field energy, no second dimension because a static
    // field has none. The VARIANCE end (z=1, red, below) is a ring whose radius
    // IS that feature's input-conditional energy, at its field phase, twisted
    // into a corkscrew. A pure-bias field therefore stays a tight blue fan
    // converging on the axis; learned variance is literally the fan spilling
    // open into a red spiral underneath it.
    const segCol = new Array(N * SAMP);
    const gx = new Float32Array(N * SAMP), gy = new Float32Array(N * SAMP), gz = new Float32Array(N * SAMP);
    for (let i = 0; i < N; i++) {
        const b = Math.max(bias[i], 0), v = Math.max(vr[i], 0);
        const bx = Math.sqrt(b / bmax) * 2 - 1;   // flat bias axis
        const rv = Math.sqrt(v / bmax);           // flare radius = variance
        const t = b + v > 1e-9 ? v / (b + v) : 0;
        const rel = Math.min(1, t / tref);   // variance share vs the heaviest feature
        const a = angle[i], o = i * SAMP;
        for (let s = 0; s < SAMP; s++) {
            const z = s / STEPS, wgt = 1 - z, th = a + z * TWIST;
            gx[o + s] = bx * wgt + rv * Math.cos(th) * z;   // flat fan -> ring morph
            gy[o + s] = rv * Math.sin(th) * z;
            gz[o + s] = (0.5 - z) * HEIGHT;                 // pre-centered; bias on top, the spiral hangs below
            const c = sampleColormap('bias_variance', rel * z);   // blue bias base -> colormap(rel) variance tip
            segCol[o + s] = `rgb(${c[0]}, ${c[1]}, ${c[2]})`;
        }
    }
    // Reusable per-frame buffers (allocated once -> no GC churn in the hot loop).
    const psx = new Float32Array(N * SAMP), psy = new Float32Array(N * SAMP);
    const dmean = new Float32Array(N), order = new Int32Array(N);
    for (let i = 0; i < N; i++) order[i] = i;

    const draw = () => {
        const frame = spinFrame();
        if (!canvas.isConnected) { canvas._strandsRAF = null; return; }
        if (deckCardParked(canvas)) { canvas._strandsRAF = requestAnimationFrame(draw); return; }
        const wrapper = canvas.parentElement;
        const w = wrapper.clientWidth, h = wrapper.clientHeight;
        if (w < 2 || h < 2) { canvas._strandsRAF = requestAnimationFrame(draw); return; }
        if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; }

        const { textColor, gridColor } = getThemeColors();
        ctx.clearRect(0, 0, w, h);
        ctx.fillStyle = gridColor;
        ctx.fillRect(0, 0, w, h);

        const cx = w / 2, cy = h / 2, scale = Math.min(w, h) * 0.30;
        const cosA = Math.cos(frame * 0.005), sinA = Math.sin(frame * 0.005);

        // Rotate + project every precomputed point (branchless), and accumulate
        // each strand's mean depth for back-to-front ordering.
        for (let i = 0; i < N; i++) {
            const o = i * SAMP;
            let dsum = 0;
            for (let s = 0; s < SAMP; s++) {
                const j = o + s, X = gx[j], Y = gy[j], Z = gz[j];
                const Xs = X * cosA - Y * sinA, Ys = X * sinA + Y * cosA;
                psx[j] = cx + Xs * scale;
                psy[j] = cy - (Z * cosE - Ys * sinE) * scale;
                dsum += Ys * cosE + Z * sinE;
            }
            dmean[i] = dsum / SAMP;
        }
        order.sort((a, b) => dmean[a] - dmean[b]);  // back-to-front

        // One continuous hair per feature - a full warp in X, Y, Z, colored by
        // its bias/variance balance.
        ctx.lineWidth = 1.3;
        ctx.lineJoin = 'round';
        for (let k = 0; k < N; k++) {
            const i = order[k], o = i * SAMP;
            ctx.globalAlpha = 0.2 + 0.5 * ((dmean[i] + 1.5) / 3);
            // Draw the gradient as runs of constant (colormap-quantised) color so
            // it stays a smooth blue->red gradient at a few strokes per hair, not
            // one per segment. Adjacent runs share their junction point.
            let s = 0;
            while (s < STEPS) {
                const c = segCol[o + s + 1];   // color of segment s -> s+1
                ctx.strokeStyle = c;
                ctx.beginPath();
                ctx.moveTo(psx[o + s], psy[o + s]);
                let e = s + 1;
                ctx.lineTo(psx[o + e], psy[o + e]);
                while (e < STEPS && segCol[o + e + 1] === c) {
                    e++;
                    ctx.lineTo(psx[o + e], psy[o + e]);
                }
                ctx.stroke();
                s = e;
            }
        }
        ctx.globalAlpha = 1;

        const sep = data.separated || 0;
        ctx.fillStyle = textColor;
        ctx.font = '11px monospace';
        ctx.fillText(`variance ${(100 * sep).toFixed(0)}% of field energy`, 10, 16);
        ctx.fillText(
            sep < 0.01
                ? 'pure bias - the spiral has not opened yet'
                : 'flare = variance energy, hue = share vs the heaviest',
            10, 30
        );

        // Spectrum key, named by the end it belongs to: the flat end is blue
        // (bias), the spiral it falls into is red (variance).
        const lo = sampleColormap('bias_variance', 0), hi = sampleColormap('bias_variance', 1);
        ctx.fillStyle = `rgb(${lo[0]}, ${lo[1]}, ${lo[2]})`;
        ctx.fillText('bias (flat)', 10, h - 10);
        ctx.fillStyle = textColor;
        ctx.fillText('-', 82, h - 10);
        ctx.fillStyle = `rgb(${hi[0]}, ${hi[1]}, ${hi[2]})`;
        ctx.fillText('variance (spiral)', 92, h - 10);

        canvas._strandsRAF = requestAnimationFrame(draw);
    };
    canvas._strandsRAF = requestAnimationFrame(draw);
}

/**
 * HALO energy ring: a polar map of the batch's radial energy. Each token's
 * embedding has a mean-square radius; HALO drives them onto a shell of radius
 * sqrt(1 - 2/D). We paint the radii histogram as concentric rings - bright
 * where consensus embeddings pile onto the shell (the ring of bias), dark
 * toward the origin (the abstain sink) and beyond (variance, no structure).
 */
function renderHaloRing(canvas, data) {
    if (canvas._haloRAF) cancelAnimationFrame(canvas._haloRAF);
    const radii = data.radii || [];
    const BINS = radii.length;
    if (BINS < 2) return;

    const ctx = canvas.getContext('2d');
    const rMax = data.r_max || 1, shell = data.shell_r || 0;
    let frame = 0;

    const draw = () => {
        if (!canvas.isConnected) { canvas._haloRAF = null; return; }
        if (deckCardParked(canvas)) { canvas._haloRAF = requestAnimationFrame(draw); return; }
        const wrapper = canvas.parentElement;
        const w = wrapper.clientWidth, h = wrapper.clientHeight;
        if (w < 2 || h < 2) { canvas._haloRAF = requestAnimationFrame(draw); return; }
        if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; }

        const { textColor } = getThemeColors();
        ctx.clearRect(0, 0, w, h);
        ctx.fillStyle = '#000';            // the void: pure variance has no structure
        ctx.fillRect(0, 0, w, h);

        const cx = w / 2, cy = h / 2, maxR = Math.min(w, h) * 0.42;
        const thick = (maxR / BINS) + 1.2;

        // Outer -> inner so the bright shell sits cleanly over the dark interior.
        for (let b = BINS - 1; b >= 0; b--) {
            const rData = ((b + 0.5) / BINS) * rMax;
            const cr = (rData / rMax) * maxR;
            const dens = Math.min(1, Math.max(0, radii[b]));
            if (dens <= 0.002) continue;
            const c = sampleColormap('halo_energy', dens);
            ctx.strokeStyle = `rgb(${c[0]}, ${c[1]}, ${c[2]})`;
            ctx.lineWidth = thick;
            ctx.beginPath();
            ctx.arc(cx, cy, cr, 0, 2 * Math.PI);
            ctx.stroke();
        }

        // Faint marker for the theoretical shell radius sqrt(1 - 2/D).
        if (shell > 0) {
            ctx.strokeStyle = 'rgba(120, 200, 255, 0.35)';
            ctx.lineWidth = 1;
            ctx.setLineDash([4, 4]);
            ctx.beginPath();
            ctx.arc(cx, cy, (shell / rMax) * maxR, 0, 2 * Math.PI);
            ctx.stroke();
            ctx.setLineDash([]);
        }

        ctx.fillStyle = textColor;
        ctx.font = '11px monospace';
        ctx.fillText(`ring of bias @ r=${shell.toFixed(3)} - inner/outer void = variance`, 10, 16);
        ctx.fillText(`${data.n || 0} tokens`, 10, h - 10);

        frame++;
        canvas._haloRAF = requestAnimationFrame(draw);
    };
    canvas._haloRAF = requestAnimationFrame(draw);
}


/**
 * RLCT landscape renderer: the loss-geometry terrain.
 *
 * Payload contract (from praxis.metrics.rlct.probe_landscape): ``grid`` is a
 * rows x cols array of loss values, ``z_min``/``z_max`` bound it, ``lambda_hat``
 * is the scalar coefficient (may be null), ``step`` stamps the probe.
 *
 * Heightfield = loss, so low-loss basins sink into valleys and high-loss walls
 * rise into ridges. Color reads the Singular-Learning-Theory geometry directly:
 *   - cyan pools fill the flat low-loss basins (low LLC, high bias),
 *   - magenta/red climbs the steep high-curvature slopes (high LLC, high variance),
 *   - grey hillshade is the corpus-average relief between.
 * A fixed world-space light keeps the relief stable while a slow camera spin
 * gives depth; the per-quad colors are computed once and only the projection
 * updates each frame.
 */
function renderRLCTMesh(canvas, data) {
    if (canvas._rlctRAF) cancelAnimationFrame(canvas._rlctRAF);
    const grid = data && data.grid;
    if (!Array.isArray(grid) || grid.length < 2 || !Array.isArray(grid[0])) return;
    const R = grid.length, C = grid[0].length;
    if (C < 2) return;

    const zMin = (typeof data.z_min === 'number') ? data.z_min : Math.min(...grid.flat());
    const zMax = (typeof data.z_max === 'number') ? data.z_max : Math.max(...grid.flat());
    const denom = Math.max(zMax - zMin, 1e-9);

    const HEIGHT = 0.85;          // vertical relief in world units
    const TILT = 56 * Math.PI / 180;
    const WATER = 0.17;           // height fraction below which basins flood
    const LIGHT = (() => { const l = [-0.42, -0.5, 0.76]; const n = Math.hypot(...l); return l.map(v => v / n); })();

    // World vertices (camera-independent) + normalized heights.
    const VX = [], VY = [], VH = [], H01 = [];
    for (let i = 0; i < R; i++) {
        H01.push([]);
        for (let j = 0; j < C; j++) {
            const h = (grid[i][j] - zMin) / denom;     // 0 = basin floor, 1 = peak
            H01[i].push(h);
            VX.push((j / (C - 1)) * 2 - 1);
            VY.push((i / (R - 1)) * 2 - 1);
            VH.push(h * HEIGHT);
        }
    }
    const vidx = (i, j) => i * C + j;

    // Per-vertex local curvature = |discrete Laplacian of loss| (edge-clamped).
    // This is the SLT signal the color reads: near-zero curvature is a flat,
    // degenerate direction (low LLC / bias); high curvature is a sharp wall
    // (high LLC / variance). It is distinct from the mesh's visual slope.
    const curv = [];
    let curvMax = 1e-9;
    for (let i = 0; i < R; i++) {
        curv.push([]);
        for (let j = 0; j < C; j++) {
            const c = H01[i][j];
            const up = H01[Math.max(0, i - 1)][j], dn = H01[Math.min(R - 1, i + 1)][j];
            const lf = H01[i][Math.max(0, j - 1)], rt = H01[i][Math.min(C - 1, j + 1)];
            const k = Math.abs(4 * c - up - dn - lf - rt);
            curv[i].push(k);
            if (k > curvMax) curvMax = k;
        }
    }

    const smoothstep = (a, b, x) => { const t = Math.max(0, Math.min(1, (x - a) / (b - a))); return t * t * (3 - 2 * t); };

    // Per-quad base color, computed once from the fixed-light hillshade.
    const quads = [];
    for (let i = 0; i < R - 1; i++) {
        for (let j = 0; j < C - 1; j++) {
            const a = vidx(i, j), b = vidx(i, j + 1), c = vidx(i + 1, j);
            // Surface normal from two edges of the cell (world space) -> hillshade.
            const e1 = [VX[b] - VX[a], VY[b] - VY[a], VH[b] - VH[a]];
            const e2 = [VX[c] - VX[a], VY[c] - VY[a], VH[c] - VH[a]];
            let nx = e1[1] * e2[2] - e1[2] * e2[1];
            let ny = e1[2] * e2[0] - e1[0] * e2[2];
            let nz = e1[0] * e2[1] - e1[1] * e2[0];
            const nl = Math.hypot(nx, ny, nz) || 1;
            nx /= nl; ny /= nl; nz /= nl;
            if (nz < 0) { nx = -nx; ny = -ny; nz = -nz; }
            const shade = Math.max(0.2, Math.min(1, nx * LIGHT[0] + ny * LIGHT[1] + nz * LIGHT[2]));
            const cellH = (H01[i][j] + H01[i][j + 1] + H01[i + 1][j] + H01[i + 1][j + 1]) / 4;
            const cellK = (curv[i][j] + curv[i][j + 1] + curv[i + 1][j] + curv[i + 1][j + 1]) / 4 / curvMax;

            let r, g, bl;
            if (cellH < WATER) {                       // flooded basin -> cyan pool
                r = 14 + 26 * shade;
                g = 120 + 110 * shade;
                bl = 150 + 95 * shade;
            } else {
                const grey = 52 + 168 * shade;          // corpus-average relief
                const t = smoothstep(0.18, 0.7, cellK);  // red where curvature is high
                r = grey * (1 - t) + 216 * t;
                g = grey * (1 - t) + 46 * t;
                bl = grey * (1 - t) + 128 * t;
            }
            quads.push({ a, b, c, d: vidx(i + 1, j + 1), color: `rgb(${r | 0},${g | 0},${bl | 0})` });
        }
    }

    const ctx = canvas.getContext('2d');
    const cosE = Math.cos(TILT), sinE = Math.sin(TILT);
    const sx = new Float32Array(R * C), sy = new Float32Array(R * C), sd = new Float32Array(R * C);

    const lam = (typeof data.lambda_hat === 'number') ? data.lambda_hat : null;

    const draw = () => {
        const frame = spinFrame();
        if (!canvas.isConnected) { canvas._rlctRAF = null; return; }
        if (deckCardParked(canvas)) { canvas._rlctRAF = requestAnimationFrame(draw); return; }

        const wrapper = canvas.parentElement;
        const w = wrapper.clientWidth, h = wrapper.clientHeight;
        if (w < 2 || h < 2) { canvas._rlctRAF = requestAnimationFrame(draw); return; }
        if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; }

        const { textColor, gridColor } = getThemeColors();
        ctx.clearRect(0, 0, w, h);
        ctx.fillStyle = gridColor;
        ctx.fillRect(0, 0, w, h);

        const cx = w / 2, cy = h / 2 + h * 0.06;
        const scale = Math.min(w, h) * 0.34;
        const cosA = Math.cos(frame * 0.004), sinA = Math.sin(frame * 0.004);

        for (let k = 0; k < R * C; k++) {
            const Xs = VX[k] * cosA - VY[k] * sinA;
            const Ys = VX[k] * sinA + VY[k] * cosA;
            sx[k] = cx + Xs * scale;
            sy[k] = cy - (VH[k] * cosE - Ys * sinE) * scale;
            sd[k] = Ys * cosE + VH[k] * sinE;          // depth: larger = nearer
        }

        // Painter's algorithm: far quads first.
        quads.sort((p, q) =>
            (sd[p.a] + sd[p.b] + sd[p.c] + sd[p.d]) - (sd[q.a] + sd[q.b] + sd[q.c] + sd[q.d]));

        ctx.lineJoin = 'round';
        for (const qd of quads) {
            ctx.beginPath();
            ctx.moveTo(sx[qd.a], sy[qd.a]);
            ctx.lineTo(sx[qd.b], sy[qd.b]);
            ctx.lineTo(sx[qd.d], sy[qd.d]);
            ctx.lineTo(sx[qd.c], sy[qd.c]);
            ctx.closePath();
            ctx.fillStyle = qd.color;
            ctx.fill();
            ctx.strokeStyle = 'rgba(0,0,0,0.12)';   // faint sampling grid
            ctx.lineWidth = 0.5;
            ctx.stroke();
        }

        ctx.fillStyle = textColor;
        ctx.font = '12px sans-serif';
        ctx.textAlign = 'left';
        const lamStr = lam === null ? 'λ̂ n/a' : `λ̂ = ${lam.toFixed(3)}`;
        ctx.fillText(lamStr, 10, 18);
        ctx.fillText(`loss ${zMin.toFixed(3)} .. ${zMax.toFixed(3)}`, 10, 34);
        if (typeof data.step === 'number') {
            ctx.textAlign = 'right';
            ctx.fillText(`step ${data.step}`, w - 10, 18);
        }

        canvas._rlctRAF = requestAnimationFrame(draw);
    };
    draw();
}

/**
 * Shared 3D terrain renderer for the weight-geometry cards. Builds a height
 * field from a normalized grid, shades it with a fixed world-space light, and
 * spins it under a close, oblique camera so the plane overflows the card edges
 * for a more sculptural, less map-like read. Non-square grids keep cell aspect
 * (the longer axis spans the viewport, the shorter is scaled in).
 *
 * spec: { R, C, heightAt(i,j)->[0,1], colorAt(i,j)->[r,g,b 0..255],
 *         rafKey, tilt(deg), zoom, heightScale, overlay(ctx,w,h,textColor) }
 */
function terrainMesh(canvas, spec) {
    const rafKey = spec.rafKey || '_terrainRAF';
    if (canvas[rafKey]) cancelAnimationFrame(canvas[rafKey]);
    const R = spec.R, C = spec.C;
    if (R < 2 || C < 2) return;

    const HS = spec.heightScale ?? 0.95;
    const tilt = (spec.tilt ?? 42) * Math.PI / 180;
    const zoom = spec.zoom ?? 0.52;
    const spin = spec.spin ?? 0.004;
    const LIGHT = (() => { const l = [-0.42, -0.5, 0.76]; const n = Math.hypot(...l); return l.map(v => v / n); })();

    // Keep cells roughly square: the longer axis fills [-1, 1], the shorter is
    // scaled proportionally so a tall/wide weight matrix isn't distorted.
    const ax = (C - 1) >= (R - 1) ? 1 : (C - 1) / Math.max(1, R - 1);
    const ay = (R - 1) >= (C - 1) ? 1 : (R - 1) / Math.max(1, C - 1);

    const n = R * C;
    const VX = new Float32Array(n), VY = new Float32Array(n), VH = new Float32Array(n);
    for (let i = 0; i < R; i++) {
        for (let j = 0; j < C; j++) {
            const k = i * C + j;
            VX[k] = ((j / (C - 1)) * 2 - 1) * ax;
            VY[k] = ((i / (R - 1)) * 2 - 1) * ay;
            VH[k] = spec.heightAt(i, j) * HS;
        }
    }
    const vidx = (i, j) => i * C + j;

    const quads = [];
    for (let i = 0; i < R - 1; i++) {
        for (let j = 0; j < C - 1; j++) {
            const a = vidx(i, j), b = vidx(i, j + 1), c = vidx(i + 1, j), d = vidx(i + 1, j + 1);
            const e1x = VX[b] - VX[a], e1y = VY[b] - VY[a], e1z = VH[b] - VH[a];
            const e2x = VX[c] - VX[a], e2y = VY[c] - VY[a], e2z = VH[c] - VH[a];
            let nx = e1y * e2z - e1z * e2y, ny = e1z * e2x - e1x * e2z, nz = e1x * e2y - e1y * e2x;
            const nl = Math.hypot(nx, ny, nz) || 1;
            nx /= nl; ny /= nl; nz /= nl;
            if (nz < 0) { nx = -nx; ny = -ny; nz = -nz; }
            const shade = 0.35 + 0.65 * Math.max(0, Math.min(1, nx * LIGHT[0] + ny * LIGHT[1] + nz * LIGHT[2]));
            const col = spec.colorAt(i, j);
            quads.push({ a, b, c, d, color: `rgb(${(col[0] * shade) | 0},${(col[1] * shade) | 0},${(col[2] * shade) | 0})` });
        }
    }
    const drawEdges = quads.length < 4000;  // dense weight fields skip grid lines

    const ctx = canvas.getContext('2d');
    const cosE = Math.cos(tilt), sinE = Math.sin(tilt);
    let lastT = 0;
    const sx = new Float32Array(n), sy = new Float32Array(n), sd = new Float32Array(n);

    const draw = (t) => {
        const frame = spinFrame(1000 / 32);
        if (!canvas.isConnected) { canvas[rafKey] = null; return; }
        if (deckCardParked(canvas)) { canvas[rafKey] = requestAnimationFrame(draw); return; }
        // Throttle to ~30fps: these are ambient spinning terrains, and several
        // animate at once on the Dynamics tab - 60fps each is what lagged.
        if (t && lastT && t - lastT < 32) { canvas[rafKey] = requestAnimationFrame(draw); return; }
        lastT = t || 0;

        const wrapper = canvas.parentElement;
        const w = wrapper.clientWidth, h = wrapper.clientHeight;
        if (w < 2 || h < 2) { canvas[rafKey] = requestAnimationFrame(draw); return; }
        if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; }

        const { textColor, gridColor } = getThemeColors();
        ctx.clearRect(0, 0, w, h);
        ctx.fillStyle = gridColor;
        ctx.fillRect(0, 0, w, h);

        const cx = w / 2, cy = h / 2 + h * 0.10;
        const scale = Math.min(w, h) * zoom;
        const cosA = Math.cos(frame * spin), sinA = Math.sin(frame * spin);

        for (let k = 0; k < n; k++) {
            const Xs = VX[k] * cosA - VY[k] * sinA;
            const Ys = VX[k] * sinA + VY[k] * cosA;
            sx[k] = cx + Xs * scale;
            sy[k] = cy - (VH[k] * cosE - Ys * sinE) * scale;
            sd[k] = Ys * cosE + VH[k] * sinE;
        }
        quads.sort((p, q) =>
            (sd[p.a] + sd[p.b] + sd[p.c] + sd[p.d]) - (sd[q.a] + sd[q.b] + sd[q.c] + sd[q.d]));

        ctx.lineJoin = 'round';
        for (const qd of quads) {
            ctx.beginPath();
            ctx.moveTo(sx[qd.a], sy[qd.a]);
            ctx.lineTo(sx[qd.b], sy[qd.b]);
            ctx.lineTo(sx[qd.d], sy[qd.d]);
            ctx.lineTo(sx[qd.c], sy[qd.c]);
            ctx.closePath();
            ctx.fillStyle = qd.color;
            ctx.fill();
            if (drawEdges) { ctx.strokeStyle = 'rgba(0,0,0,0.10)'; ctx.lineWidth = 0.5; ctx.stroke(); }
        }

        if (spec.overlay) spec.overlay(ctx, w, h, textColor);
        canvas[rafKey] = requestAnimationFrame(draw);
    };
    draw();
}

/**
 * Parameter manifold renderer: the PCA terrain of a structured weight's rows.
 * Height = row density (the cloud's shape: a Gaussian hill for an unstructured
 * layer, rings/arms for a harmonic or crystal classifier), color = mean row amplitude.
 */
function renderParamManifold(canvas, data) {
    const density = data && data.density, tint = data && data.tint;
    if (!Array.isArray(density) || density.length < 2 || !Array.isArray(density[0])) return;
    const R = density.length, C = density[0].length;
    const lmax = Math.log1p(Math.max(data.max_count || 1, 1));
    terrainMesh(canvas, {
        R, C, rafKey: '_manifoldRAF', tilt: 42, zoom: 0.54, heightScale: 0.95,
        heightAt: (i, j) => lmax > 0 ? Math.log1p(density[i][j]) / lmax : 0,
        colorAt: (i, j) => sampleColormap('praxis_heat', tint ? tint[i][j] : 0),
        overlay: (ctx, w, h, tc) => {
            ctx.fillStyle = tc; ctx.font = '12px sans-serif'; ctx.textAlign = 'left';
            if (data.weight_name) ctx.fillText(data.weight_name, 10, 18);
            if (typeof data.var_explained === 'number')
                ctx.fillText(`top-2 PCA var ${(data.var_explained * 100).toFixed(0)}%`, 10, 34);
            if (typeof data.n_points === 'number') {
                ctx.textAlign = 'right'; ctx.fillText(`${data.n_points} rows`, w - 10, 18);
            }
        },
    });
}

/**
 * Weight-geometry renderer: the WHOLE model as one smooth terrain. The backend
 * flattens every parameter, chunks + PCA-projects them, and bins into a blurred
 * density grid - so height is where weight-chunks cluster in PCA space (the
 * model's central mass + structured satellites), color is mean chunk amplitude.
 * No single layer, no hairy per-element noise.
 */
function renderParamField(canvas, data) {
    const height = data && data.height, tint = data && data.tint;
    if (!Array.isArray(height) || height.length < 2 || !Array.isArray(height[0])) return;
    const R = height.length, C = height[0].length;
    terrainMesh(canvas, {
        R, C, rafKey: '_fieldRAF', tilt: 40, zoom: 0.56, heightScale: 1.1,
        heightAt: (i, j) => height[i][j],
        colorAt: (i, j) => sampleColormap('praxis_heat', tint ? tint[i][j] : height[i][j]),
        overlay: (ctx, w, h, tc) => {
            ctx.fillStyle = tc; ctx.font = '12px sans-serif'; ctx.textAlign = 'left';
            ctx.fillText('whole model', 10, 18);
            if (typeof data.var_explained === 'number')
                ctx.fillText(`top-2 PCA var ${(data.var_explained * 100).toFixed(0)}%`, 10, 34);
            if (typeof data.n_params === 'number') {
                ctx.textAlign = 'right';
                const m = data.n_params >= 1e6 ? `${(data.n_params / 1e6).toFixed(1)}M` : `${data.n_params}`;
                ctx.fillText(`${m} params`, w - 10, 18);
            }
        },
    });
}

/**
 * Regime river: the N memory cores as species-over-time bands (after NEAT
 * Fig. 7). Time runs DOWN the EMA horizon (newest at the bottom); each row is
 * split by the blend weights (band width = share), and brightness = each core's
 * forecast fitness. Colors are theme-aware (accent = core A, next palette hues
 * for B, C, ...). The floor shows as a width no band drops below. Row layout is
 * [w_0..w_{N-1}, fit_0..fit_{N-1}]; N is inferred as row.length / 2, so this
 * renders 2, 3, or more regimes without change. Band names come from
 * ``data.labels``.
 */
function renderRegimeRiver(canvas, data, options) {
    const river = (data && data.river) || [];
    if (!river.length) return;
    const wrap = canvas.parentElement;
    const w = wrap.clientWidth, h = wrap.clientHeight;
    canvas.width = w; canvas.height = h;
    const ctx = canvas.getContext('2d');
    const { gridColor, textColor } = getThemeColors();
    ctx.fillStyle = gridColor; ctx.fillRect(0, 0, w, h);
    const N = Math.max(1, Math.floor(river[0].length / 2));  // regimes per row
    const labels = (data && data.labels) || [];
    const names = Array.from({ length: N }, (_, k) => labels[k] || `core ${String.fromCharCode(65 + k)}`);
    const cols = Array.from({ length: N }, (_, k) => chartLineColor(k));
    const clamp01 = (v) => Math.max(0, Math.min(1, v));
    const clampX = (x) => Math.max(24, Math.min(w - 24, x));

    // Display smoothing (leaky integrator). The N per-step weights sum to 1, so a
    // sparse core firing (the KAN takes ~1/3 on the 1-in-4 steps it runs) forces
    // A and B to dip in lockstep - a hard square wave that reads as jagged spikes
    // across every band. But the residual stream CARRIES a regime's contribution
    // forward after it is added; it does not vanish the instant that core sits a
    // step out. So each band is shown as a causal EMA (old -> new) of its true
    // per-step weight and fitness: the square wave becomes a peak that rises when
    // the core fires and relaxes as later steps fill in. This is a moving average
    // of the REAL weights - nothing invented - and a per-column EMA preserves the
    // sum-to-1 width, so rows still fill the chart exactly.
    const SMOOTH = 0.3;  // EMA weight on the current step; lower = flatter bands
    const flow = river.map((r) => r.slice());
    for (let i = 1; i < flow.length; i++)
        for (let j = 0; j < flow[i].length; j++)
            flow[i][j] = SMOOTH * river[i][j] + (1 - SMOOTH) * flow[i - 1][j];

    // Legend strip (top): a swatch + name per regime, ALL N shown regardless of
    // band widths - so a sparse core (the KAN is 0-width on most rows) is always
    // named, the way every other card's legend works. Drawn on the plain
    // background strip, so the name uses the theme text colour.
    const legendH = 24, sw = 11, gap = 5, pad = 16;
    ctx.font = 'bold 12px sans-serif'; ctx.textBaseline = 'middle'; ctx.textAlign = 'left';
    const entryW = names.map((nm) => sw + gap + ctx.measureText(nm).width);
    const totalW = entryW.reduce((a, b) => a + b, 0) + pad * (N - 1);
    let lx = Math.max(6, (w - totalW) / 2);
    names.forEach((nm, k) => {
        ctx.fillStyle = cols[k];
        ctx.fillRect(lx, legendH / 2 - sw / 2, sw, sw);
        ctx.fillStyle = textColor;
        ctx.fillText(nm, lx + sw + gap, legendH / 2 + 0.5);
        lx += entryW[k] + pad;
    });

    // The river fills the area below the legend strip.
    const top = legendH, n = river.length, rh = (h - top) / n;

    // Each row: N stacked horizontal segments, left-to-right by cumulative weight
    // (width = share). Fitness modulates brightness but never washes the hue out.
    // The LAST band is drawn to the right edge so a row always fills the full
    // width exactly (no rounding gap on the right).
    for (let i = 0; i < n; i++) {
        const row = flow[i], y = top + i * rh, hh = Math.ceil(rh);
        let x = 0;
        for (let k = 0; k < N; k++) {
            const seg = (k === N - 1) ? (w - x) : row[k] * w;
            ctx.globalAlpha = 0.55 + 0.4 * clamp01(row[N + k]);
            ctx.fillStyle = cols[k];
            ctx.fillRect(Math.round(x), y, Math.ceil(seg), hh);
            x += row[k] * w;
        }
    }
    ctx.globalAlpha = 1;

    // Trace each internal boundary (cumulative weight) down the horizon in the
    // background colour - a clean seam whose migration reads as it moves.
    ctx.strokeStyle = gridColor; ctx.lineWidth = 1.5;
    for (let k = 0; k < N - 1; k++) {
        ctx.beginPath();
        for (let i = 0; i < n; i++) {
            let cum = 0;
            for (let j = 0; j <= k; j++) cum += flow[i][j];
            const x = cum * w, y = top + i * rh + rh / 2;
            i === 0 ? ctx.moveTo(x, y) : ctx.lineTo(x, y);
        }
        ctx.stroke();
    }

    // Percentage splits stay ON the chart: solid black on a white halo, legible
    // over any band colour and theme. EVERY module is labelled at both the oldest
    // and newest row (so 3 modules => 6 numbers, always). The numbers are the
    // smoothed shares, so they match the visible band widths - a sparse core
    // reads its recent (leaky-integrated) contribution, not a stark 0%.
    const label = (text, x, y) => {
        ctx.lineJoin = 'round';
        ctx.lineWidth = 3.5; ctx.strokeStyle = '#ffffff'; ctx.strokeText(text, x, y);
        ctx.fillStyle = '#000000'; ctx.fillText(text, x, y);
    };
    const pct = (v) => (v * 100).toFixed(1) + '%';
    ctx.font = 'bold 12px sans-serif'; ctx.textAlign = 'center';
    const labelRow = (row, y, baseline) => {
        ctx.textBaseline = baseline;
        let c = 0;
        for (let k = 0; k < N; k++) {
            // A near-zero band sits at the seam (c); nudge it inward so its number
            // clears the neighbour's rather than stacking on the boundary.
            const centre = row[k] < 0.02 ? c - 0.03 : c + row[k] / 2;
            c += row[k];
            label(pct(row[k]), clampX(centre * w), y);
        }
    };
    labelRow(flow[0], top + 13, 'top');        // oldest
    labelRow(flow[n - 1], h - 8, 'bottom');    // newest
    ctx.textBaseline = 'alphabetic';
}

/**
 * Squarified treemap layout (Bruls, Huizing & van Wijk).
 *
 * Lays `items` ({value, ...}) into the rect, greedily filling strips along the
 * shorter side and closing a strip when adding the next item would worsen its
 * worst aspect ratio. Returns [{item, x, y, w, h}] - tiles whose AREA is
 * proportional to value, which is the whole point: share is readable as size.
 */
function squarifyLayout(items, x0, y0, w0, h0) {
    const out = [];
    const vals = (items || []).filter((it) => it.value > 0);
    if (!vals.length || w0 <= 1 || h0 <= 1) return out;
    const total = vals.reduce((s, it) => s + it.value, 0);
    if (total <= 0) return out;

    const scale = (w0 * h0) / total;
    const queue = vals
        .map((it) => ({ ref: it, area: it.value * scale }))
        .sort((a, b) => b.area - a.area);

    const worst = (row, side) => {
        if (!row.length || side <= 0) return Infinity;
        let sum = 0, mx = -Infinity, mn = Infinity;
        for (const r of row) {
            sum += r.area;
            if (r.area > mx) mx = r.area;
            if (r.area < mn) mn = r.area;
        }
        if (sum <= 0 || mn <= 0) return Infinity;
        const s2 = sum * sum, side2 = side * side;
        return Math.max((side2 * mx) / s2, s2 / (side2 * mn));
    };

    let x = x0, y = y0, w = w0, h = h0, i = 0;
    while (i < queue.length && w > 0.5 && h > 0.5) {
        const side = Math.min(w, h);
        const row = [];
        while (i < queue.length) {
            if (row.length && worst(row.concat([queue[i]]), side) > worst(row, side)) break;
            row.push(queue[i]);
            i++;
        }
        if (!row.length) break;
        const rowArea = row.reduce((s, r) => s + r.area, 0);
        if (w >= h) {
            const thick = Math.min(w, rowArea / h);
            let cy = y;
            for (const r of row) {
                const rh = (r.area / rowArea) * h;
                out.push({ item: r.ref, x, y: cy, w: thick, h: rh });
                cy += rh;
            }
            x += thick;
            w -= thick;
        } else {
            const thick = Math.min(h, rowArea / w);
            let cx = x;
            for (const r of row) {
                const rw = (r.area / rowArea) * w;
                out.push({ item: r.ref, x: cx, y, w: rw, h: thick });
                cx += rw;
            }
            y += thick;
            h -= thick;
        }
    }
    return out;
}

/**
 * Compute-time treemap: where the training step's GPU time goes.
 *
 * Outer tiles are module CLASSES, subdivided into the individual modules of
 * that class - qdirstat for compute. A ranked table underneath carries the
 * numbers the tiles cannot hold. Both are drawn on the one canvas the card
 * shell provides, so nothing here fights the deck's DOM.
 *
 * Payload: praxis/metrics/compute.py :: ComputeProfiler.snapshot().
 */
function renderComputeTreemap(canvas, data, options = {}) {
    const groups = (data?.groups || []).filter((g) => g.ms > 0);
    if (!groups.length) return;

    const wrapper = canvas.parentElement;
    const cssW = wrapper.clientWidth;
    const cssH = wrapper.clientHeight;
    const dpr = window.devicePixelRatio || 1;
    canvas.width = Math.round(cssW * dpr);
    canvas.height = Math.round(cssH * dpr);
    canvas.style.width = `${cssW}px`;
    canvas.style.height = `${cssH}px`;

    const ctx = canvas.getContext('2d');
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, cssW, cssH);

    const { textColor, gridColor } = getThemeColors();
    const isDark = state.theme === 'dark';
    const muted = isDark ? 'rgba(224,224,224,0.62)' : 'rgba(31,31,31,0.62)';
    const hue0 = currentAccentHue();

    // Classes get rotating hues off the brand accent so tiles stay on-palette
    // and distinguishable; the non-module buckets are deliberately colourless
    // so nobody reads them as a slow layer. Returns the lightness too, so the
    // label can pick its own contrast rather than trusting the page theme -
    // a pale tile in dark mode still needs dark text.
    const tileStyle = (g, idx, depth) => {
        if (g.outside) return { fill: isDark ? 'hsl(0,0%,34%)' : 'hsl(0,0%,74%)', lum: isDark ? 34 : 74 };
        if (g.residual) return { fill: isDark ? 'hsl(0,0%,27%)' : 'hsl(0,0%,82%)', lum: isDark ? 27 : 82 };
        const hue = (hue0 + idx * 47) % 360;
        const lum = isDark ? 36 + depth * 11 : 66 - depth * 9;
        return { fill: `hsl(${hue}, ${isDark ? 38 : 46}%, ${lum}%)`, lum };
    };
    const inkFor = (lum) => (lum > 52 ? '#101010' : '#f4f4f4');
    const ellipsize = (s, max) => {
        if (ctx.measureText(s).width <= max) return s;
        let out = s;
        while (out.length > 1 && ctx.measureText(`${out}…`).width > max) out = out.slice(0, -1);
        return `${out}…`;
    };

    const headerH = 20;
    const tableRows = Math.min(8, groups.reduce((n, g) => n + (g.children?.length || 0), 0));
    const tableH = tableRows ? 22 + tableRows * 15 : 0;
    const mapTop = headerH;
    const mapH = Math.max(60, cssH - headerH - tableH - 6);

    // ── header ────────────────────────────────────────────────────────────
    ctx.font = '11px system-ui, sans-serif';
    ctx.textBaseline = 'middle';
    ctx.fillStyle = muted;
    ctx.textAlign = 'left';
    // Compiled runs can only see the forward pass (aot_autograd collapses
    // backward into one opaque node), so say so rather than letting the card
    // imply it covers the whole step.
    const fwdOnly = data.mode === 'forward';
    const cov = typeof data.coverage === 'number' ? `${(data.coverage * 100).toFixed(0)}% attributed` : '';
    const left = `${data.samples ?? 0} samples · 1 step in ${data.interval ?? '?'} · EMA α=${data.ema_alpha ?? '?'}`;
    ctx.fillText(left, 2, mapTop / 2);
    ctx.textAlign = 'right';
    const right = fwdOnly ? `forward only (compiled) · ${cov}` : cov;
    ctx.fillText(right, cssW - 2, mapTop / 2);

    // ── treemap ───────────────────────────────────────────────────────────
    const outer = squarifyLayout(
        groups.map((g) => ({ value: g.ms, group: g })),
        0, mapTop, cssW, mapH
    );

    outer.forEach((cell, idx) => {
        const g = cell.item.group;
        const kids = (g.children || []).filter((c) => c.ms > 0);

        const base = tileStyle(g, idx, 0);
        ctx.fillStyle = base.fill;
        ctx.fillRect(cell.x, cell.y, cell.w, cell.h);

        // Subdivide into individual modules when there is room to see them.
        let ink = inkFor(base.lum);
        if (kids.length > 1 && cell.w > 34 && cell.h > 26) {
            const sub = tileStyle(g, idx, 1);
            const inner = squarifyLayout(
                kids.map((c) => ({ value: c.ms, child: c })),
                cell.x + 1, cell.y + 1, Math.max(0, cell.w - 2), Math.max(0, cell.h - 2)
            );
            ctx.fillStyle = sub.fill;
            for (const tile of inner) {
                ctx.fillRect(tile.x, tile.y, Math.max(0, tile.w - 1), Math.max(0, tile.h - 1));
            }
            if (inner.length) ink = inkFor(sub.lum);
        }

        ctx.strokeStyle = isDark ? 'rgba(0,0,0,0.55)' : 'rgba(255,255,255,0.85)';
        ctx.lineWidth = 1.5;
        ctx.strokeRect(cell.x, cell.y, cell.w, cell.h);

        // Label only where it fits, and truncate on a character boundary - a
        // silently clipped "ConvBloc" reads as a different class than ConvBlock.
        if (cell.w > 46 && cell.h > 24) {
            ctx.save();
            ctx.beginPath();
            ctx.rect(cell.x, cell.y, cell.w, cell.h);
            ctx.clip();
            ctx.textAlign = 'left';
            ctx.fillStyle = ink;
            ctx.font = '600 11px system-ui, sans-serif';
            ctx.fillText(ellipsize(g.name, cell.w - 8), cell.x + 4, cell.y + 11);
            if (cell.h > 38) {
                ctx.font = '10px system-ui, sans-serif';
                ctx.globalAlpha = 0.82;
                ctx.fillText(`${(g.share * 100).toFixed(1)}%`, cell.x + 4, cell.y + 24);
                ctx.globalAlpha = 1;
            }
            ctx.restore();
        }
    });

    if (!tableH) return;

    // ── ranked table ──────────────────────────────────────────────────────
    const rows = [];
    for (const g of groups) {
        for (const c of g.children || []) {
            if (c.ms > 0) rows.push({ ...c, cls: g.name });
        }
    }
    rows.sort((a, b) => b.ms - a.ms);

    const top = mapTop + mapH + 6;
    ctx.strokeStyle = gridColor;
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(0, top);
    ctx.lineTo(cssW, top);
    ctx.stroke();

    const colShare = cssW - 4;
    const colBwd = colShare - 46;
    const colFwd = colBwd - 46;
    const colCalls = colFwd - 42;
    const nameW = Math.max(60, colCalls - 18);

    ctx.font = '10px system-ui, sans-serif';
    ctx.fillStyle = muted;
    ctx.textAlign = 'left';
    ctx.fillText('MODULE', 2, top + 11);
    ctx.textAlign = 'right';
    ctx.fillText('calls', colCalls, top + 11);
    ctx.fillText('fwd', colFwd, top + 11);
    ctx.fillText('bwd', colBwd, top + 11);
    ctx.fillText('share', colShare, top + 11);

    const fit = (s, max) => {
        if (ctx.measureText(s).width <= max) return s;
        let out = s;
        while (out.length > 3 && ctx.measureText(`…${out}`).width > max) out = out.slice(1);
        return `…${out}`;
    };

    rows.slice(0, tableRows).forEach((r, i) => {
        const y = top + 26 + i * 15;
        ctx.font = '10px system-ui, sans-serif';
        ctx.textAlign = 'left';
        ctx.fillStyle = textColor;
        // Right-truncate from the LEFT: module paths differ in their tail
        // (…locals.1.block.attn), so the head is the disposable part.
        ctx.fillText(fit(r.name, nameW), 2, y);
        ctx.textAlign = 'right';
        ctx.fillStyle = muted;
        ctx.fillText(r.calls >= 0.05 ? r.calls.toFixed(1) : '-', colCalls, y);
        ctx.fillText(r.fwd_ms > 0 ? r.fwd_ms.toFixed(1) : '-', colFwd, y);
        ctx.fillText(r.bwd_ms > 0 ? r.bwd_ms.toFixed(1) : '-', colBwd, y);
        ctx.fillStyle = textColor;
        ctx.fillText(`${(r.share * 100).toFixed(1)}%`, colShare, y);
    });
}

/**
 * Parameter treemap: where the model's parameters live.
 *
 * The compute treemap's sibling. Outer tiles are the Praxis classes holding
 * parameters, inner tiles the modules that register them; area is share of the
 * model. The sparse share of each tile (lookup tables, a few rows per token) is
 * drawn as a lighter band along its bottom, sized to that share.
 *
 * Payload: praxis/metrics/parameters.py :: parameter_snapshot().
 */
function renderParameterTreemap(canvas, data, options = {}) {
    const groups = (data?.groups || []).filter((g) => g.count > 0);
    if (!groups.length) return;

    const wrapper = canvas.parentElement;
    const cssW = wrapper.clientWidth;
    const cssH = wrapper.clientHeight;
    const dpr = window.devicePixelRatio || 1;
    canvas.width = Math.round(cssW * dpr);
    canvas.height = Math.round(cssH * dpr);
    canvas.style.width = `${cssW}px`;
    canvas.style.height = `${cssH}px`;

    const ctx = canvas.getContext('2d');
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, cssW, cssH);

    const { textColor, gridColor } = getThemeColors();
    const isDark = state.theme === 'dark';
    const muted = isDark ? 'rgba(224,224,224,0.62)' : 'rgba(31,31,31,0.62)';
    const hue0 = currentAccentHue();
    const sat = isDark ? 38 : 46;
    const lift = isDark ? 24 : 20;

    const tileLum = (g, depth) => {
        if (g.residual) return isDark ? 27 : 82;
        return isDark ? 36 + depth * 11 : 66 - depth * 9;
    };
    const fillOf = (g, idx, lum) => (g.residual
        ? `hsl(0,0%,${lum}%)`
        : `hsl(${(hue0 + idx * 47) % 360}, ${sat}%, ${lum}%)`);
    const inkFor = (lum) => (lum > 52 ? '#101010' : '#f4f4f4');
    const human = (n) => {
        if (n >= 1e9) return `${(n / 1e9).toFixed(2)}B`;
        if (n >= 1e6) return `${(n / 1e6).toFixed(1)}M`;
        if (n >= 1e3) return `${(n / 1e3).toFixed(1)}K`;
        return `${n}`;
    };
    const ellipsize = (s, max) => {
        if (ctx.measureText(s).width <= max) return s;
        let out = s;
        while (out.length > 1 && ctx.measureText(`${out}…`).width > max) out = out.slice(0, -1);
        return `${out}…`;
    };

    // Every painted rectangle, last on top, so a label can take its ink from
    // whatever actually sits under it - a fully sparse tile is pale throughout.
    const painted = [];
    const paint = (x, y, w, h, fill, lum) => {
        if (w <= 0 || h <= 0) return;
        ctx.fillStyle = fill;
        ctx.fillRect(x, y, w, h);
        painted.push({ x, y, w, h, lum });
    };
    const lumAt = (px, py, fallback) => {
        for (let i = painted.length - 1; i >= 0; i--) {
            const r = painted[i];
            if (px >= r.x && px < r.x + r.w && py >= r.y && py < r.y + r.h) return r.lum;
        }
        return fallback;
    };
    // Faint diagonal hatching marks a sparse band even where a whole tile is
    // sparse and there is no dense part beside it to look lighter than.
    const hatch = (x, y, w, h) => {
        ctx.save();
        ctx.beginPath();
        ctx.rect(x, y, w, h);
        ctx.clip();
        ctx.strokeStyle = isDark ? 'rgba(255,255,255,0.18)' : 'rgba(255,255,255,0.30)';
        ctx.lineWidth = 1;
        ctx.beginPath();
        for (let d = -h; d < w; d += 6) {
            ctx.moveTo(x + d, y + h);
            ctx.lineTo(x + d + h, y);
        }
        ctx.stroke();
        ctx.restore();
    };
    // A tile with its sparse share as a lighter band along the bottom.
    const paintTile = (x, y, w, h, g, idx, depth, frac) => {
        const lum = tileLum(g, depth);
        paint(x, y, w, h, fillOf(g, idx, lum), lum);
        const band = h * Math.min(1, Math.max(0, frac || 0));
        if (band >= 0.5) {
            const pale = Math.min(94, lum + lift);
            paint(x, y + h - band, w, band, fillOf(g, idx, pale), pale);
            hatch(x, y + h - band, w, band);
        }
    };

    const headerH = 20;
    const tableRows = Math.min(8, groups.reduce((n, g) => n + (g.children?.length || 0), 0));
    const tableH = tableRows ? 22 + tableRows * 15 : 0;
    const mapTop = headerH;
    const mapH = Math.max(60, cssH - headerH - tableH - 6);

    // ── header ────────────────────────────────────────────────────────────
    ctx.font = '11px system-ui, sans-serif';
    ctx.textBaseline = 'middle';
    ctx.fillStyle = muted;
    ctx.textAlign = 'left';
    const total = data.total || groups.reduce((s, g) => s + g.count, 0);
    const sparse = data.sparse || 0;
    const sparseText = sparse ? ` · ${human(sparse)} sparse (${((sparse / total) * 100).toFixed(0)}% of the model)` : '';
    ctx.fillText(`${human(total)} parameters${sparseText}`, 2, mapTop / 2);
    if (sparse) {
        ctx.textAlign = 'right';
        const legend = 'lighter = sparse';
        ctx.fillText(legend, cssW - 2, mapTop / 2);
        const lw = ctx.measureText(legend).width;
        const sw = 10, sx = cssW - 2 - lw - sw - 5, sy = mapTop / 2 - 5;
        const lum = tileLum({}, 0);
        ctx.fillStyle = `hsl(${hue0}, ${sat}%, ${lum}%)`;
        ctx.fillRect(sx, sy, sw, 5);
        ctx.fillStyle = `hsl(${hue0}, ${sat}%, ${Math.min(94, lum + lift)}%)`;
        ctx.fillRect(sx, sy + 5, sw, 5);
        hatch(sx, sy + 5, sw, 5);
    }

    // ── treemap ───────────────────────────────────────────────────────────
    const outer = squarifyLayout(
        groups.map((g) => ({ value: g.count, group: g })),
        0, mapTop, cssW, mapH
    );

    outer.forEach((cell, idx) => {
        const g = cell.item.group;
        const kids = (g.children || []).filter((c) => c.count > 0);

        if (kids.length > 1 && cell.w > 34 && cell.h > 26) {
            paint(cell.x, cell.y, cell.w, cell.h, fillOf(g, idx, tileLum(g, 0)), tileLum(g, 0));
            const inner = squarifyLayout(
                kids.map((c) => ({ value: c.count, child: c })),
                cell.x + 1, cell.y + 1, Math.max(0, cell.w - 2), Math.max(0, cell.h - 2)
            );
            for (const tile of inner) {
                const c = tile.item.child;
                paintTile(tile.x, tile.y, Math.max(0, tile.w - 1), Math.max(0, tile.h - 1),
                    g, idx, 1, c.sparse / c.count);
            }
        } else {
            paintTile(cell.x, cell.y, cell.w, cell.h, g, idx, 0, g.sparse / g.count);
        }

        ctx.strokeStyle = isDark ? 'rgba(0,0,0,0.55)' : 'rgba(255,255,255,0.85)';
        ctx.lineWidth = 1.5;
        ctx.strokeRect(cell.x, cell.y, cell.w, cell.h);

        if (cell.w > 46 && cell.h > 24) {
            ctx.save();
            ctx.beginPath();
            ctx.rect(cell.x, cell.y, cell.w, cell.h);
            ctx.clip();
            ctx.textAlign = 'left';
            ctx.fillStyle = inkFor(lumAt(cell.x + 4, cell.y + 11, tileLum(g, 0)));
            ctx.font = '600 11px system-ui, sans-serif';
            ctx.fillText(ellipsize(g.name, cell.w - 8), cell.x + 4, cell.y + 11);
            if (cell.h > 38) {
                ctx.font = '10px system-ui, sans-serif';
                ctx.globalAlpha = 0.82;
                const sparsePct = g.sparse > 0 ? ` · ${((g.sparse / g.count) * 100).toFixed(1)}% sparse` : '';
                ctx.fillText(ellipsize(`${human(g.count)} · ${(g.share * 100).toFixed(1)}% of model${sparsePct}`, cell.w - 8), cell.x + 4, cell.y + 24);
                ctx.globalAlpha = 1;
            }
            ctx.restore();
        }
    });

    if (!tableH) return;

    // ── ranked table ──────────────────────────────────────────────────────
    const rows = [];
    for (const g of groups) {
        for (const c of g.children || []) {
            if (c.count > 0) rows.push({ ...c, cls: g.name });
        }
    }
    rows.sort((a, b) => b.count - a.count);

    const top = mapTop + mapH + 6;
    ctx.strokeStyle = gridColor;
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(0, top);
    ctx.lineTo(cssW, top);
    ctx.stroke();

    const colShare = cssW - 4;
    const colSparse = colShare - 50;
    const colCount = colSparse - 50;
    const nameW = Math.max(60, colCount - 60);

    ctx.font = '10px system-ui, sans-serif';
    ctx.fillStyle = muted;
    ctx.textAlign = 'left';
    ctx.fillText('MODULE', 2, top + 11);
    ctx.textAlign = 'right';
    ctx.fillText('count', colCount, top + 11);
    ctx.fillText('sparse', colSparse, top + 11);
    ctx.fillText('share', colShare, top + 11);

    const fit = (s, max) => {
        if (ctx.measureText(s).width <= max) return s;
        let out = s;
        while (out.length > 3 && ctx.measureText(`…${out}`).width > max) out = out.slice(1);
        return `…${out}`;
    };

    rows.slice(0, tableRows).forEach((r, i) => {
        const y = top + 26 + i * 15;
        ctx.font = '10px system-ui, sans-serif';
        ctx.textAlign = 'left';
        ctx.fillStyle = textColor;
        // Module paths differ in their tail, so the head is what gets cut.
        ctx.fillText(fit(r.name, nameW), 2, y);
        ctx.textAlign = 'right';
        ctx.fillStyle = muted;
        ctx.fillText(human(r.count), colCount, y);
        ctx.fillText(r.sparse > 0 ? `${((r.sparse / r.count) * 100).toFixed(0)}%` : '-', colSparse, y);
        ctx.fillStyle = textColor;
        ctx.fillText(`${(r.share * 100).toFixed(1)}%`, colShare, y);
    });
}

const SNAPSHOT_RENDERERS = {
    heatmap_2d: renderHeatmap2D,
    compute_treemap: renderComputeTreemap,
    parameter_treemap: renderParameterTreemap,
    regime_river: renderRegimeRiver,
    halo_ring: renderHaloRing,
    harmonic_spiral: renderHarmonicSpiral,
    harmonic_curve: renderHarmonicCurve,
    field_traces: renderFieldTraces,
    corr_matrix: renderCorrMatrix,
    harmonic_staircase: renderHarmonicStaircase,
    harmonic_strands: renderHarmonicStrands,
    rlct_mesh: renderRLCTMesh,
    param_manifold: renderParamManifold,
    param_field: renderParamField,
    inner_world: (canvas, data) => renderInnerWorld(canvas, data, deckCardParked),
};

/**
 * Single-series scalar over training steps (no legend needed).
 */
function createScalarMetricChart(canvasId, dynamics, key, yLabel, yType) {
    const steps = dynamics.steps || [];
    const values = dynamics[key];
    if (!values) return;

    const data = steps.map((step, idx) => ({
        x: step, y: values[idx]
    })).filter(p => p.y !== null && p.y !== undefined);

    const ctx = document.getElementById(canvasId);
    if (!ctx) return;

    const { textColor, gridColor, tooltipBg } = getThemeColors();
    const options = baseChartOptions(yLabel, yType, textColor, gridColor, tooltipBg);
    options.plugins.legend.display = false;

    dynamicsCharts[canvasId] = upsertChart(dynamicsCharts[canvasId], ctx, {
        type: 'line',
        data: { datasets: [makeLineDataset(yLabel, data, chartLineColor(0))] },
        options
    });
}

// Several same-scale metrics on one chart (e.g. min/mean/max), one line each.
function createMultiSeriesMetricChart(canvasId, dynamics, series, yLabel, yType) {
    const steps = dynamics.steps || [];
    const ctx = document.getElementById(canvasId);
    if (!ctx) return;

    const datasets = [];
    series.forEach(({ key, label }, idx) => {
        const values = dynamics[key];
        if (!values) return;
        const data = steps.map((step, i) => ({ x: step, y: values[i] }))
            .filter(p => p.y !== null && p.y !== undefined);
        datasets.push(makeLineDataset(label, data, chartLineColor(idx)));
    });
    if (datasets.length === 0) return;

    const { textColor, gridColor, tooltipBg } = getThemeColors();
    const options = baseChartOptions(yLabel, yType, textColor, gridColor, tooltipBg);

    dynamicsCharts[canvasId] = upsertChart(dynamicsCharts[canvasId], ctx, { type: 'line', data: { datasets }, options });
}

// ─── Expert charts (conditional) ────────────────────────────────────────────

/**
 * Expert gradient norms chart (log scale)
 */
function createExpertGradNormsChart(canvasId, dynamics, layers) {
    const steps = dynamics.steps || [];
    const datasets = [];

    const metricKeys = Object.keys(dynamics).filter(k =>
        k.match(/^layer_\d+_expert_\d+_grad_norm$/)
    );
    const experts = Array.from(new Set(
        metricKeys.map(k => parseInt(k.match(/expert_(\d+)_/)[1]))
    )).sort((a, b) => a - b);

    layers.forEach(layer => {
        experts.forEach(expert => {
            const key = `layer_${layer}_expert_${expert}_grad_norm`;
            if (!dynamics[key]) return;

            const values = dynamics[key];
            const data = steps.map((step, idx) => ({
                x: step, y: values[idx]
            })).filter(p => p.y !== null && p.y !== undefined);

            const color = chartLineColor(expert);
            datasets.push(makeLineDataset(`L${layer} E${expert}`, data, color));
        });
    });

    renderChart(canvasId, datasets, 'Gradient Norm (L2, Log Scale)', 'logarithmic');
}

/**
 * Expert gradient variance chart (log scale)
 */
function createExpertGradVarsChart(canvasId, dynamics, layers) {
    const steps = dynamics.steps || [];
    const datasets = [];

    const metricKeys = Object.keys(dynamics).filter(k =>
        k.match(/^layer_\d+_expert_\d+_grad_var$/)
    );
    const experts = Array.from(new Set(
        metricKeys.map(k => parseInt(k.match(/expert_(\d+)_/)[1]))
    )).sort((a, b) => a - b);

    layers.forEach(layer => {
        experts.forEach(expert => {
            const key = `layer_${layer}_expert_${expert}_grad_var`;
            if (!dynamics[key]) return;

            const values = dynamics[key];
            const data = steps.map((step, idx) => ({
                x: step, y: values[idx]
            })).filter(p => p.y !== null && p.y !== undefined);

            const color = chartLineColor(expert);
            datasets.push(makeLineDataset(`L${layer} E${expert}`, data, color));
        });
    });

    renderChart(canvasId, datasets, 'Gradient Variance (Log Scale)', 'logarithmic');
}

// ─── Halting histogram ──────────────────────────────────────────────────────

/**
 * Halting loop-count distribution: grouped vertical bar chart. Training series
 * shows the log-normal Poisson samples; eval series shows where KL-halting
 * actually cut the loop short (or max_loops when it ran to full depth). An
 * equilibrium solve that waits for several loops under tolerance also logs its
 * relapses (a dip under, then back over) by loop: drawn as lines, each a share
 * of that mode's solves.
 */
function createHaltingHistogramChart(canvasId, dynamics, buckets) {
    const ctx = document.getElementById(canvasId);
    if (!ctx) return;

    const { textColor, gridColor, tooltipBg } = getThemeColors();

    const labels = buckets.rs.map(r => `r=${r}`);
    const trainCounts = buckets.rs.map(r => latestValue(dynamics[`halting/train_r_${r}`]) || 0);
    const evalCounts = buckets.rs.map(r => latestValue(dynamics[`halting/eval_r_${r}`]) || 0);

    const trainTotal = trainCounts.reduce((a, b) => a + b, 0);
    const evalTotal = evalCounts.reduce((a, b) => a + b, 0);
    const trainFreq = trainTotal > 0 ? trainCounts.map(c => c / trainTotal) : trainCounts;
    const evalFreq = evalTotal > 0 ? evalCounts.map(c => c / evalTotal) : evalCounts;

    const datasets = [];
    [['train', trainTotal, 2], ['eval', evalTotal, 3]].forEach(([mode, total, color]) => {
        const counts = buckets.rs.map(r => latestValue(dynamics[`halting/${mode}_relapse_r_${r}`]) || 0);
        if (total > 0 && counts.some(c => c > 0)) {
            datasets.push({
                type: 'line',
                label: `Relapses (${mode === 'train' ? 'training' : 'inference'})`,
                data: counts.map(c => c / total),
                borderColor: chartLineColor(color),
                backgroundColor: chartLineColor(color),
                borderWidth: 2,
                pointRadius: 2,
                order: 0
            });
        }
    });
    if (trainTotal > 0) {
        datasets.push({
            label: `Training (random, n=${trainTotal})`,
            data: trainFreq,
            backgroundColor: chartLineColor(0) + '80',
            borderColor: chartLineColor(0),
            borderWidth: 2
        });
    }
    if (evalTotal > 0) {
        datasets.push({
            label: `Inference (learned, n=${evalTotal})`,
            data: evalFreq,
            backgroundColor: chartLineColor(1) + '80',
            borderColor: chartLineColor(1),
            borderWidth: 2
        });
    }

    dynamicsCharts[canvasId] = upsertChart(dynamicsCharts[canvasId], ctx, {
        type: 'bar',
        data: { labels, datasets },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            plugins: {
                legend: {
                    display: true,
                    position: 'top',
                    labels: { color: textColor, usePointStyle: true, padding: 12 }
                },
                tooltip: {
                    backgroundColor: tooltipBg,
                    titleColor: textColor,
                    bodyColor: textColor,
                    borderColor: gridColor,
                    borderWidth: 1,
                    padding: 12,
                    callbacks: {
                        label: (tctx) => `${tctx.dataset.label}: ${(tctx.parsed.y * 100).toFixed(1)}%`
                    }
                }
            },
            scales: {
                x: {
                    title: { display: true, text: 'Recurrence Loops', color: textColor },
                    ticks: { color: textColor },
                    grid: { display: false }
                },
                y: {
                    title: { display: true, text: 'Frequency', color: textColor },
                    ticks: {
                        color: textColor,
                        callback: (v) => `${(v * 100).toFixed(0)}%`
                    },
                    grid: { color: gridColor },
                    beginAtZero: true
                }
            }
        }
    });
}

// Mixture-of-widths profile: active inner-width fraction per recurrent depth.
// A filled arch over depth - inflating early, decaying through the tail - so you
// can see at a glance that features grow at the front of the stack and thin out
// late. (When the schedule is learned, this arch will move over training.)
function createWidthProfileChart(canvasId, dynamics, depths) {
    const ctx = document.getElementById(canvasId);
    if (!ctx || !depths) return;

    const { textColor, gridColor, tooltipBg } = getThemeColors();

    const labels = depths.map(d => `d${d}`);
    const fracs = depths.map(d => latestValue(dynamics[`width/active_d${d}`]) || 0);

    dynamicsCharts[canvasId] = upsertChart(dynamicsCharts[canvasId], ctx, {
        type: 'line',
        data: {
            labels,
            datasets: [{
                label: 'Active width',
                data: fracs,
                borderColor: chartLineColor(0),
                backgroundColor: chartLineColor(0) + '33',
                borderWidth: 2,
                fill: true,
                tension: 0.35,
                pointRadius: 2
            }]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            plugins: {
                legend: { display: false },
                tooltip: {
                    backgroundColor: tooltipBg,
                    titleColor: textColor,
                    bodyColor: textColor,
                    borderColor: gridColor,
                    borderWidth: 1,
                    padding: 12,
                    callbacks: {
                        label: (tctx) => `${(tctx.parsed.y * 100).toFixed(1)}% of inner width`
                    }
                }
            },
            scales: {
                x: {
                    title: { display: true, text: 'Recurrent Depth', color: textColor },
                    ticks: { color: textColor },
                    grid: { display: false }
                },
                y: {
                    title: { display: true, text: 'Active Width', color: textColor },
                    ticks: {
                        color: textColor,
                        callback: (v) => `${(v * 100).toFixed(0)}%`
                    },
                    grid: { color: gridColor },
                    beginAtZero: true,
                    max: 1
                }
            }
        }
    });
}

// Mixture-of-widths over training: faint per-depth strata (the arch held over
// time) plus a bold realized-mean line that wanders as halting changes how deep
// the loop runs. Together: the distribution shape AND its movement over time.
function createWidthEvolutionChart(canvasId, dynamics, depths) {
    if (!depths) return;
    const steps = dynamics.steps || [];
    const series = (key) => steps
        .map((step, idx) => ({ x: step, y: (dynamics[key] || [])[idx] }))
        .filter(p => p.y !== null && p.y !== undefined);

    const datasets = depths.map(d => {
        const ds = makeLineDataset(`d${d}`, series(`width/active_d${d}`), chartLineColor(d));
        ds.borderWidth = 1;
        ds.borderColor = chartLineColor(d) + '66';  // faint strata
        return ds;
    });

    const realized = series('width/realized_mean');
    if (realized.length) {
        const { textColor } = getThemeColors();
        const bold = makeLineDataset('realized mean', realized, textColor);
        bold.borderWidth = 2.5;
        datasets.push(bold);
    }

    renderChart(canvasId, datasets, 'Active Width', 'linear');
}

// ─── Activation curves ──────────────────────────────────────────────────────

/**
 * Fetch activation curves from the API and render forward + derivative charts.
 */
async function loadActivationCurves() {
    const forwardCanvas = document.getElementById('dynamics-activation-forward');
    const backwardCanvas = document.getElementById('dynamics-activation-backward');
    if (!forwardCanvas || !backwardCanvas) return;

    try {
        const response = await fetch('/api/activation_curves');
        if (!response.ok) throw new Error(`API returned ${response.status}`);
        const data = await response.json();

        const curves = data.curves || [];
        // Caller tag: the activation module class(es) that produced these curves.
        const callers = curves.map(c => c.type).filter(Boolean);
        ['activation-forward-title', 'activation-backward-title'].forEach((id, i) => {
            const el = document.getElementById(id);
            if (!el) return;
            const base = i === 0 ? 'Activation Forward' : 'Activation Derivative';
            el.innerHTML = base + callerTag(callers, callers.length > 1);
        });

        const subtitle = document.getElementById('activation-forward-subtitle');
        if (subtitle) {
            const uniqueTypes = [...new Set(curves.map(c => c.type).filter(Boolean))];
            const typeStr = uniqueTypes.length === 1
                ? uniqueTypes[0]
                : uniqueTypes.length > 1
                    ? `${uniqueTypes.length} types: ${uniqueTypes.join(', ')}`
                    : '';
            const suffix = 'line = representative feature (median of primary param); shaded band = 10-90 percentile across all features.';
            subtitle.textContent = typeStr
                ? `${typeStr} - ${suffix}`
                : `Per-module curves using live parameters. ${suffix}`;
        }

        if (curves.length === 0) {
            [forwardCanvas, backwardCanvas].forEach(canvas => {
                const ctx = canvas.getContext('2d');
                ctx.clearRect(0, 0, canvas.width, canvas.height);
            });
            return;
        }

        renderActivationChart('dynamics-activation-forward', curves, 'forward', 'Output');
        renderActivationChart('dynamics-activation-backward', curves, 'backward', 'dy/dx');
    } catch (error) {
        console.error('[Dynamics] Activation curves failed to load:', error);
    }
}

function renderActivationChart(canvasId, curves, field, yLabel) {
    const ctx = document.getElementById(canvasId);
    if (!ctx) return;

    const { textColor, gridColor, tooltipBg } = getThemeColors();

    const datasets = [];
    const lowKey = `${field}_low`;
    const highKey = `${field}_high`;

    curves.forEach((curve, idx) => {
        const color = chartLineColor(idx);
        const label = curve.type ? `${curve.name} (${curve.type})` : curve.name;
        const meanData = curve.x.map((x, i) => ({ x, y: curve[field][i] }));

        if (Array.isArray(curve[lowKey]) && Array.isArray(curve[highKey])) {
            const lowData = curve.x.map((x, i) => ({ x, y: curve[lowKey][i] }));
            const highData = curve.x.map((x, i) => ({ x, y: curve[highKey][i] }));
            datasets.push({
                label: `__band_low__${label}`,
                data: lowData,
                borderColor: 'transparent',
                backgroundColor: 'transparent',
                pointRadius: 0,
                fill: false,
                showLine: true
            });
            datasets.push({
                label: `__band_high__${label}`,
                data: highData,
                borderColor: 'transparent',
                backgroundColor: color + '25',
                pointRadius: 0,
                fill: '-1',
                showLine: true
            });
        }

        datasets.push(makeLineDataset(label, meanData, color));
    });

    const options = baseChartOptions(yLabel, 'linear', textColor, gridColor, tooltipBg);
    options.scales.x.title.text = 'Input';
    // Chart.js's built-in legend can't scroll and consumes a lot of vertical
    // space with many curves; we render a scrollable custom legend instead.
    options.plugins.legend.display = false;
    if (!options.plugins.tooltip.filter) {
        options.plugins.tooltip.filter = (tctx) => !tctx.dataset.label.startsWith('__band_');
    }

    const chart = upsertChart(dynamicsCharts[canvasId], ctx, {
        type: 'line',
        data: { datasets },
        options
    });
    dynamicsCharts[canvasId] = chart;

    renderScrollableLegend(`${canvasId}-legend`, chart);
}

/**
 * Render a scrollable HTML legend with Show/Hide-all controls.
 *
 * - Skips `__band_*` band datasets (activation charts use these for the
 *   shaded percentile envelope) and pairs visibility toggles so hiding a
 *   row also hides its band siblings.
 * - Visibility changes flow through `chart.setDatasetVisibility` (no
 *   internal render) and are flushed once via `chart.update('none')` inside
 *   `requestAnimationFrame`, so the click handler returns immediately and
 *   the row's muted-class repaint isn't blocked by Chart.js's canvas
 *   redraw. "Hide all" of N series becomes one frame, not N.
 */
function renderScrollableLegend(legendId, chart) {
    const container = document.getElementById(legendId);
    if (!container) return;

    container.innerHTML = '';

    const controls = document.createElement('div');
    controls.className = 'chart-legend-controls';

    const items = document.createElement('div');
    items.className = 'chart-legend-items';

    const rowsByIdx = new Map();

    const flushVisibility = (changes) => {
        requestAnimationFrame(() => {
            changes.forEach(({ idx, visible }) => {
                chart.setDatasetVisibility(idx, visible);
            });
            chart.update('none');
        });
    };

    const pairedIndices = (ds, idx) => {
        const out = [idx];
        chart.data.datasets.forEach((peer, i) => {
            if (
                peer.label === `__band_low__${ds.label}` ||
                peer.label === `__band_high__${ds.label}`
            ) {
                out.push(i);
            }
        });
        return out;
    };

    chart.data.datasets.forEach((ds, idx) => {
        if (ds.label && ds.label.startsWith('__band_')) return;

        const row = document.createElement('button');
        row.type = 'button';
        row.className = 'chart-legend-item';
        row.dataset.idx = String(idx);

        const swatch = document.createElement('span');
        swatch.className = 'chart-legend-swatch';
        swatch.style.background = ds.borderColor || '#888';

        const label = document.createElement('span');
        label.className = 'chart-legend-label';
        label.textContent = ds.label;

        row.appendChild(swatch);
        row.appendChild(label);

        row.addEventListener('click', () => {
            const nextVisible = !chart.isDatasetVisible(idx);
            row.classList.toggle('muted', !nextVisible);
            flushVisibility(
                pairedIndices(ds, idx).map((i) => ({ idx: i, visible: nextVisible }))
            );
        });

        rowsByIdx.set(idx, row);
        items.appendChild(row);
    });

    const toggleAll = (visible) => {
        const changes = [];
        chart.data.datasets.forEach((_, i) => {
            changes.push({ idx: i, visible });
        });
        rowsByIdx.forEach((row) => row.classList.toggle('muted', !visible));
        flushVisibility(changes);
    };

    const makeControlButton = (text, onClick) => {
        const btn = document.createElement('button');
        btn.type = 'button';
        btn.className = 'chart-legend-control';
        btn.textContent = text;
        btn.addEventListener('click', onClick);
        return btn;
    };

    controls.appendChild(makeControlButton('Show all', () => toggleAll(true)));
    controls.appendChild(makeControlButton('Hide all', () => toggleAll(false)));

    container.appendChild(controls);
    container.appendChild(items);
}

// ─── Cleanup ────────────────────────────────────────────────────────────────

/**
 * Destroy all dynamics charts
 */
export function destroyAllDynamicsCharts() {
    Object.keys(dynamicsCharts).forEach(key => {
        if (dynamicsCharts[key]) {
            dynamicsCharts[key].destroy();
            delete dynamicsCharts[key];
        }
    });
}
