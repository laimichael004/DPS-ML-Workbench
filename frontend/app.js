const $ = (id) => document.getElementById(id);
const state = { meta: null, leaderboard: [] };
const fmt = (x, d = 2) => Number(x).toLocaleString(undefined, { maximumFractionDigits: d });
const short = (x) => {
  x = Math.abs(x);
  return x >= 1e9 ? (x / 1e9).toFixed(2) + 'b' : x >= 1e6 ? (x / 1e6).toFixed(1) + 'm' : x >= 1e3 ? (x / 1e3).toFixed(1) + 'k' : x.toFixed(0);
};

async function get(url, opts) {
  const response = await fetch(url, opts);
  if (!response.ok) throw new Error(await response.text());
  return response.json();
}

function tabs() {
  document.querySelectorAll('.nav-item').forEach((button) => {
    button.onclick = () => {
      document.querySelectorAll('.nav-item, .tab-panel').forEach((element) => element.classList.remove('active'));
      button.classList.add('active');
      $('tab-' + button.dataset.tab).classList.add('active');
      if (button.dataset.tab === 'explain') loadPlots();
      if (button.dataset.tab === 'predict') loadSlices();
    };
  });
}

function fillContext() {
  // The public benchmark datasets remain available in the artifacts for auditability,
  // but this interactive workbench is intentionally scoped to the Lost Ark dataset.
  const raidOnly = Object.keys(state.meta.datasets).filter((name) => name === 'Lost Ark Scrapper');
  $('dataset-select').innerHTML = raidOnly.map((name) => `<option value="${name}">${name}</option>`).join('');
  $('row-count').textContent = state.meta.raid.rows;
  $('context-copy').textContent = `${state.meta.raid.allowed_bosses.length} bosses · ${state.meta.raid.support_classes.length} support classes · ${state.meta.raid.target}`;
  $('in-boss').innerHTML = state.meta.raid.allowed_bosses.map((x) => `<option>${x}</option>`).join('');
  $('in-class').innerHTML = state.meta.raid.support_classes.map((x) => `<option>${x}</option>`).join('');
  const ranges = state.meta.raid.ranges;
  $('in-scrapper-cp').value = ((ranges.scrapper_cp.min + ranges.scrapper_cp.max) / 2).toFixed(2);
  $('in-support-cp').value = ((ranges.support_cp.min + ranges.support_cp.max) / 2).toFixed(2);
  updateDifficulties();
  $('mode-select').onchange = () => { updateDifficulties(); loadLeaderboard(); };
  $('dataset-select').onchange = loadLeaderboard;
}

function updateDifficulties() {
  const boss = $('in-boss').value;
  const values = state.meta.raid.boss_difficulty_pairs[boss] || [];
  $('in-difficulty').innerHTML = values.map((x) => `<option>${x}</option>`).join('');
  $('in-boss').onchange = updateDifficulties;
}

async function loadLeaderboard() {
  const dataset = $('dataset-select').value;
  const mode = $('mode-select').value;
  state.leaderboard = await get(`/api/leaderboard?dataset=${encodeURIComponent(dataset)}&mode=${encodeURIComponent(mode)}`);
  const rows = state.leaderboard;
  const best = [...rows].sort((a, b) => a.mae - b.mae)[0];
  $('leader-metrics').innerHTML = best ? [
    ['Best MAE', short(best.mae)], ['Best R²', best.r2.toFixed(3)], ['Models', rows.length],
    ['Dataset rows', state.meta.datasets[dataset].rows]
  ].map((item) => `<div class="metric"><small>${item[0]}</small><strong>${item[1]}</strong></div>`).join('') : '';
  $('leader-table').querySelector('tbody').innerHTML = rows.map((row) => `<tr>
    <td><b>${row.model}</b></td><td class="num good">${row.r2.toFixed(3)}</td><td class="num">${short(row.rmse)}</td>
    <td class="num good">${short(row.mae)}</td><td class="num">${(row.fit_ms / 1000).toFixed(1)}s</td>
    <td class="num">${row.inference_us_per_row.toFixed(0)}μs</td><td><code>${JSON.stringify(row.best_params)}</code></td>
  </tr>`).join('') || '<tr><td colspan="7" class="empty-state">No trained artifacts for this context.</td></tr>';
  populateExplainModels(rows);
}

function populateExplainModels(rows) {
  $('explain-model').innerHTML = (rows.length ? rows : [{ model: 'Gradient Boosting' }])
    .map((row) => `<option>${row.model}</option>`).join('');
}

async function loadPlots() {
  const model = $('explain-model').value || 'Gradient Boosting';
  const dataset = $('dataset-select').value;
  const mode = $('mode-select').value;
  const plots = await get(`/api/diagnostics?dataset=${encodeURIComponent(dataset)}&mode=${encodeURIComponent(mode)}&model=${encodeURIComponent(model)}`);
  const labels = {
    shap_beeswarm: 'SHAP beeswarm', shap_bar: 'Global SHAP importance', shap_dependence: 'Top feature dependence',
    residuals: 'Residual vs predicted', actual_predicted: 'Actual vs predicted', learning_curve: 'Learning curve'
  };
  const order = ['shap_beeswarm', 'shap_bar', 'shap_dependence', 'residuals', 'actual_predicted', 'learning_curve'];
  $('plot-grid').innerHTML = order.filter((key) => plots[key] && String(plots[key]).endsWith('.png')).map((key) => `
    <div class="card plot-card"><h3>${labels[key]}</h3><img src="${plots[key]}" alt="${labels[key]} graph" loading="lazy"></div>
  `).join('') || '<div class="empty-state">Diagnostics are not available for this context.</div>';
}

$('explain-model').onchange = loadPlots;
function percent(id, out) { $(id).oninput = () => $(out).textContent = $(id).value + '%'; }
percent('in-ap', 'out-ap'); percent('in-brand', 'out-brand'); percent('in-identity', 'out-identity'); percent('in-hyper', 'out-hyper');

async function runPredict() {
  const mode = $('mode-select').value;
  const payload = {
    mode, current_boss: $('in-boss').value, difficulty: $('in-difficulty').value, support_class: $('in-class').value,
    scrapper_cp: +$('in-scrapper-cp').value, support_cp: +$('in-support-cp').value,
    support_ap: +$('in-ap').value / 100, support_brand: +$('in-brand').value / 100,
    support_identity: +$('in-identity').value / 100, support_hyper: +$('in-hyper').value / 100
  };
  const data = await get('/api/predict', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(payload) });
  const warning = $('pair-warning');
  if (!data.valid) {
    warning.hidden = false; warning.textContent = data.validation.message;
    $('prediction-cards').innerHTML = '<div class="empty-state">Prediction blocked until the Boss + Difficulty pair is valid.</div>';
    return;
  }
  warning.hidden = true;
  $('prediction-cards').innerHTML = data.predictions.map((prediction) => `<div class="prediction"><h3>${prediction.model}</h3><strong>${short(prediction.prediction)}</strong><small>estimated DPS · exact fitted artifact</small></div>`).join('');
  const best = data.predictions.find((prediction) => prediction.model === 'Gradient Boosting') || data.predictions[0];
  const maxValue = Math.max(...(best.local_shap || []).map((item) => Math.abs(item.value)), 1);
  $('local-shap').innerHTML = (best?.local_shap || []).map((item) => `<div class="bar-row"><label title="${item.feature}">${item.feature}</label><div class="bar-track"><div class="bar-fill" style="width:${Math.min(100, Math.abs(item.value) / maxValue * 100)}%"></div></div><em>${item.value >= 0 ? '+' : ''}${short(item.value)}</em></div>`).join('') || '<div class="empty-state">No local explanation.</div>';
}
$('predict-btn').onclick = runPredict;

async function loadSlices() {
  const rows = await get(`/api/slices?mode=${encodeURIComponent($('mode-select').value)}&model=Gradient%20Boosting&slice_name=${encodeURIComponent($('slice-select').value)}`);
  const max = Math.max(...rows.map((row) => row.mae), 1);
  $('slice-bars').innerHTML = rows.map((row) => `<div class="slice-row"><span title="${row.value}">${row.value}</span><div class="slice-track"><div class="slice-fill" style="width:${Math.min(100, row.mae / max * 100)}%"></div></div><b>${short(row.mae)} MAE</b></div>`).join('') || '<div class="empty-state">No slice data.</div>';
}
$('slice-select').onchange = loadSlices;
$('mode-select').addEventListener('change', () => { if ($('tab-predict').classList.contains('active')) loadSlices(); });

function driftLabels() { percent('drift-cp', 'drift-cp-out'); percent('drift-buff', 'drift-buff-out'); percent('drift-mix', 'drift-mix-out'); }
driftLabels();
async function runDrift() {
  const query = new URLSearchParams({ cp_inflation: (+$('drift-cp').value / 100).toString(), buff_decay: (+$('drift-buff').value / 100).toString(), boss_mix_shift: (+$('drift-mix').value / 100).toString() });
  const data = await get('/api/drift?' + query);
  const modelRows = Object.entries(data.models);
  $('drift-summary').textContent = `${modelRows.length} models · live`;
  $('drift-table').querySelector('tbody').innerHTML = modelRows.map(([name, row]) => `<tr><td>${name}</td><td class="num ${row.delta_r2 < 0 ? 'warn' : 'good'}">${row.delta_r2.toFixed(3)}</td><td class="num">${short(row.delta_rmse)}</td><td class="num">${short(row.delta_mae)}</td></tr>`).join('');
  $('drift-bars').innerHTML = data.drift_stats.map((row) => { const score = Math.min(1, Math.max(row.psi, row.ks || 0)); return `<div class="drift-line"><label>${row.feature}</label><div class="alert-track"><div class="alert-fill ${score > .2 ? 'high' : ''}" style="width:${score * 100}%"></div></div><span>PSI ${row.psi.toFixed(3)} · KS ${row.ks == null ? '—' : row.ks.toFixed(3)}</span></div>`; }).join('');
}
$('drift-btn').onclick = runDrift;

(async function init() {
  tabs();
  try {
    state.meta = await get('/api/metadata');
    $('health').textContent = 'Artifacts online';
    fillContext();
    await loadLeaderboard();
    await loadSlices();
  } catch (error) {
    $('health').textContent = 'Waiting for training artifacts';
    $('context-copy').textContent = error.message;
  }
})();
