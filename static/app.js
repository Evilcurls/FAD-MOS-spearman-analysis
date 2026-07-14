/* ═══════════════════════════════════════════════════════════════════════
   app.js — FAD × MOS Interactive Scatter Plot & Detail Panel
   ═══════════════════════════════════════════════════════════════════════ */

(function () {
    'use strict';

    // ─── State ───────────────────────────────────────────────────────────
    let scatterData = null;
    let currentAudio = null;
    let currentSystemId = null;

    // ─── DOM Elements ────────────────────────────────────────────────────
    const plotEl = document.getElementById('scatter-plot');
    const detailPanel = document.getElementById('detail-panel');
    const mainGrid = document.getElementById('main-grid');
    const audioPlayer = document.getElementById('audio-player');
    const nowPlayingEl = document.getElementById('now-playing');

    // ─── Init ────────────────────────────────────────────────────────────
    document.addEventListener('DOMContentLoaded', init);

    async function init() {
        await loadScatterData();
        setupDatasetSelector();
        setupReportToggle();
        loadCorrelationReport();
    }

    // ─── Load Data ───────────────────────────────────────────────────────
    async function loadScatterData() {
        try {
            const res = await fetch('/api/scatter-data');
            scatterData = await res.json();
            renderStats(scatterData);
            renderScatter(scatterData);
        } catch (e) {
            console.error('Failed to load scatter data:', e);
            plotEl.innerHTML = '<div class="empty-state"><div class="icon">⚠</div><p>Failed to load data. Make sure the pipeline has been run.</p></div>';
        }
    }

    // ─── Render Stats Cards ──────────────────────────────────────────────
    function renderStats(data) {
        const pts = data.points;
        if (!pts || pts.length === 0) return;

        const fads = pts.map(p => p.fad);
        const moss = pts.map(p => p.mos);

        // Compute correlations client-side
        const pearson = pearsonCorrelation(fads, moss);
        const spearman = spearmanCorrelation(fads, moss);

        document.getElementById('stat-pearson').textContent = pearson.toFixed(4);
        document.getElementById('stat-spearman').textContent = spearman.toFixed(4);
        document.getElementById('stat-outlier-ratio').textContent =
            (data.stats.outlier_ratio * 100).toFixed(1) + '%';
        document.getElementById('stat-systems').textContent = data.stats.total_systems;
        document.getElementById('stat-outlier-detail').textContent =
            `${data.stats.outlier_count} outlier systems`;
    }

    // ─── Render Scatter Plot ─────────────────────────────────────────────
    function renderScatter(data) {
        const pts = data.points;
        if (!pts || pts.length === 0) {
            plotEl.innerHTML = '<div class="empty-state"><div class="icon">📊</div><p>No data available. Run the pipeline first.</p></div>';
            return;
        }

        // Separate normal and outlier points
        const normal = pts.filter(p => !p.is_outlier);
        const outliers = pts.filter(p => p.is_outlier);

        // Regression line
        const fads = pts.map(p => p.fad);
        const fadMin = Math.min(...fads);
        const fadMax = Math.max(...fads);
        const slope = data.stats.regression_slope;
        const intercept = data.stats.regression_intercept;
        const regX = [fadMin, fadMax];
        const regY = regX.map(x => slope * x + intercept);

        const traces = [
            // Normal points
            {
                x: normal.map(p => p.fad),
                y: normal.map(p => p.mos),
                mode: 'markers',
                type: 'scatter',
                name: 'Normal',
                text: normal.map(p => `${p.system_id}<br>${p.real_name}<br>FAD: ${p.fad.toFixed(2)}<br>MOS: ${p.mos.toFixed(3)}`),
                hovertemplate: '%{text}<extra></extra>',
                marker: {
                    color: '#2563eb',
                    size: 8,
                    opacity: 0.7,
                    line: { color: '#1d4ed8', width: 1 },
                },
                customdata: normal.map(p => p.system_id),
            },
            // Outlier points
            {
                x: outliers.map(p => p.fad),
                y: outliers.map(p => p.mos),
                mode: 'markers',
                type: 'scatter',
                name: 'Outlier',
                text: outliers.map(p => `${p.system_id}<br>${p.real_name}<br>FAD: ${p.fad.toFixed(2)}<br>MOS: ${p.mos.toFixed(3)}<br>⚠ Outlier`),
                hovertemplate: '%{text}<extra></extra>',
                marker: {
                    color: '#dc2626',
                    size: 10,
                    opacity: 0.85,
                    symbol: 'diamond',
                    line: { color: '#991b1b', width: 1.5 },
                },
                customdata: outliers.map(p => p.system_id),
            },
            // Regression line
            {
                x: regX,
                y: regY,
                mode: 'lines',
                type: 'scatter',
                name: 'Regression',
                line: {
                    color: '#9ca3af',
                    width: 1.5,
                    dash: 'dash',
                },
                hoverinfo: 'skip',
            },
        ];

        const layout = {
            xaxis: {
                title: {
                    text: 'FAD (Fréchet Audio Distance)',
                    font: { family: 'Inter, sans-serif', size: 13, color: '#4a4a6a' },
                },
                gridcolor: '#f0f1f3',
                gridwidth: 1,
                zeroline: false,
                linecolor: '#e2e4e8',
                linewidth: 1,
                tickfont: { family: 'JetBrains Mono, monospace', size: 11, color: '#8a8aa0' },
            },
            yaxis: {
                title: {
                    text: 'MOS (Mean Opinion Score)',
                    font: { family: 'Inter, sans-serif', size: 13, color: '#4a4a6a' },
                },
                gridcolor: '#f0f1f3',
                gridwidth: 1,
                zeroline: false,
                linecolor: '#e2e4e8',
                linewidth: 1,
                tickfont: { family: 'JetBrains Mono, monospace', size: 11, color: '#8a8aa0' },
            },
            margin: { l: 60, r: 20, t: 10, b: 50 },
            plot_bgcolor: '#ffffff',
            paper_bgcolor: '#ffffff',
            showlegend: false,
            hovermode: 'closest',
            font: { family: 'Inter, sans-serif' },
        };

        const config = {
            displayModeBar: true,
            modeBarButtonsToRemove: ['lasso2d', 'select2d', 'autoScale2d'],
            displaylogo: false,
            responsive: true,
        };

        Plotly.newPlot(plotEl, traces, layout, config);

        // Click handler
        plotEl.on('plotly_click', function (eventData) {
            if (eventData.points.length > 0) {
                const pt = eventData.points[0];
                const sysId = pt.customdata;
                if (sysId) {
                    loadSystemDetail(sysId);
                }
            }
        });
    }

    // ─── System Detail ───────────────────────────────────────────────────
    async function loadSystemDetail(systemId) {
        currentSystemId = systemId;
        detailPanel.classList.remove('hidden');
        mainGrid.classList.remove('detail-hidden');

        const body = document.getElementById('detail-body');
        body.innerHTML = '<div class="loading">Loading system details…</div>';

        try {
            const res = await fetch(`/api/system/${systemId}`);
            const info = await res.json();
            renderDetail(info);
        } catch (e) {
            body.innerHTML = '<div class="empty-state"><p>Failed to load system details.</p></div>';
        }
    }

    function renderDetail(info) {
        const body = document.getElementById('detail-body');
        const outlierClass = info.is_outlier ? 'is-outlier' : 'is-normal';
        const outlierText = info.is_outlier ? '⚠ Outlier' : '✓ Normal';

        let html = `
            <div class="detail-meta">
                <div class="meta-item" style="grid-column: 1 / -1;">
                    <span class="meta-label">System</span>
                    <span class="meta-value">${info.system_id}</span>
                </div>
                <div class="meta-item" style="grid-column: 1 / -1;">
                    <span class="meta-label">Real Name</span>
                    <span class="meta-value" style="font-family: var(--font-sans); font-size: 0.84rem;">${info.real_name}</span>
                </div>
                <div class="meta-item">
                    <span class="meta-label">FAD Score</span>
                    <span class="meta-value">${info.fad != null ? info.fad.toFixed(2) : 'N/A'}</span>
                </div>
                <div class="meta-item">
                    <span class="meta-label">MOS Score</span>
                    <span class="meta-value">${info.system_mos != null ? info.system_mos.toFixed(3) : 'N/A'}</span>
                </div>
                <div class="meta-item">
                    <span class="meta-label">Utterances</span>
                    <span class="meta-value">${info.n_utterances}</span>
                </div>
                <div class="meta-item">
                    <span class="meta-label">Status</span>
                    <span class="outlier-badge ${outlierClass}">${outlierText}</span>
                </div>
            </div>

            <div class="audio-player-section">
                <h4>Audio Player</h4>
                <audio id="audio-player" controls preload="none">
                    <source src="" type="audio/wav">
                </audio>
                <div class="now-playing" id="now-playing">Select an utterance to play</div>
            </div>

            <div class="utterance-section">
                <h4>Utterances (${info.n_utterances})</h4>
                <div class="utterance-list" id="utterance-list">
        `;

        if (info.utterances && info.utterances.length > 0) {
            // Show up to 50 utterances
            const utts = info.utterances.slice(0, 50);
            for (const utt of utts) {
                html += `
                    <div class="utterance-item" data-filename="${utt.filename}" onclick="playUtterance('${utt.filename}', this)">
                        <button class="utt-play-btn" title="Play">▶</button>
                        <div class="utt-info">
                            <div class="utt-name">${utt.filename}</div>
                            <div class="utt-mos">MOS: ${utt.mos != null ? utt.mos.toFixed(3) : 'N/A'}</div>
                        </div>
                    </div>
                `;
            }
            if (info.utterances.length > 50) {
                html += `<div style="text-align:center; color: var(--text-muted); font-size: 0.72rem; padding: 8px;">
                    … and ${info.utterances.length - 50} more
                </div>`;
            }
        } else {
            html += '<div class="empty-state" style="padding: 20px;"><p>No utterances available</p></div>';
        }

        html += '</div></div>';
        body.innerHTML = html;
    }

    // ─── Audio Playback ──────────────────────────────────────────────────
    window.playUtterance = function (filename, element) {
        const player = document.getElementById('audio-player');
        const nowPlaying = document.getElementById('now-playing');

        // Remove playing class from all
        document.querySelectorAll('.utterance-item.playing').forEach(el => el.classList.remove('playing'));

        // Set source and play
        player.src = `/audio/${filename}`;
        player.load();
        player.play();
        nowPlaying.textContent = filename;

        if (element) {
            element.classList.add('playing');
        }
    };

    // ─── Close Detail Panel ──────────────────────────────────────────────
    window.closeDetail = function () {
        detailPanel.classList.add('hidden');
        mainGrid.classList.add('detail-hidden');
        currentSystemId = null;
    };

    // ─── Dataset Selector ────────────────────────────────────────────────
    function setupDatasetSelector() {
        document.querySelectorAll('.dataset-btn').forEach(btn => {
            btn.addEventListener('click', () => {
                document.querySelectorAll('.dataset-btn').forEach(b => b.classList.remove('active'));
                btn.classList.add('active');
                // VCTK is reference only — show info note
                if (btn.dataset.value === 'vctk') {
                    plotEl.innerHTML = '<div class="empty-state"><div class="icon">📌</div><p>VCTK is used as the real speech reference distribution. It does not appear on the scatter plot.</p></div>';
                } else {
                    renderScatter(scatterData);
                }
            });
        });
    }

    // ─── Correlation Report Toggle ───────────────────────────────────────
    function setupReportToggle() {
        const header = document.getElementById('report-header');
        const body = document.getElementById('report-body');
        if (header) {
            header.addEventListener('click', () => {
                header.classList.toggle('expanded');
                body.classList.toggle('visible');
            });
        }
    }

    async function loadCorrelationReport() {
        try {
            const res = await fetch('/api/correlation-report');
            const data = await res.json();
            const pre = document.getElementById('report-content');
            if (pre) {
                pre.textContent = data.report;
            }
        } catch (e) {
            console.error('Failed to load report:', e);
        }
    }

    // ─── Statistics Helpers ──────────────────────────────────────────────
    function pearsonCorrelation(x, y) {
        const n = x.length;
        const mx = x.reduce((a, b) => a + b, 0) / n;
        const my = y.reduce((a, b) => a + b, 0) / n;
        let num = 0, dx2 = 0, dy2 = 0;
        for (let i = 0; i < n; i++) {
            const dx = x[i] - mx;
            const dy = y[i] - my;
            num += dx * dy;
            dx2 += dx * dx;
            dy2 += dy * dy;
        }
        return num / Math.sqrt(dx2 * dy2);
    }

    function spearmanCorrelation(x, y) {
        const rank = arr => {
            const sorted = [...arr].map((v, i) => ({ v, i })).sort((a, b) => a.v - b.v);
            const ranks = new Array(arr.length);
            for (let i = 0; i < sorted.length; i++) {
                ranks[sorted[i].i] = i + 1;
            }
            return ranks;
        };
        return pearsonCorrelation(rank(x), rank(y));
    }

})();
