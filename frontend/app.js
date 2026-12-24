"use strict";
/* Baga AI frontend — тәуелділіксіз (vanilla JS + canvas) */
const $ = (s, el = document) => el.querySelector(s);
const nf = (n, d = 0) => Number(n).toLocaleString("ru-RU", { maximumFractionDigits: d, minimumFractionDigits: d });
const css = (v) => getComputedStyle(document.documentElement).getPropertyValue(v).trim();
const PALETTE = ["--c1", "--c2", "--c3", "--c4", "--c5"];

async function api(path, body) {
  const opt = body ? { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) } : {};
  const r = await fetch(path, opt);
  if (!r.ok) {
    let m = r.statusText;
    try { const j = await r.json(); m = typeof j.detail === "string" ? j.detail : JSON.stringify(j.detail); } catch (_) {}
    throw new Error(m);
  }
  return r.json();
}
const notice = (msg) => { const n = $("#notice"); n.hidden = !msg; n.textContent = msg || ""; };

const state = { cities: [], products: [], metrics: null, analytics: null, loaded: {}, offset: 0 };
const kz = (list, id) => (list.find((x) => x.id === id) || {}).name_kz || id;

function fillSelect(sel, items, withAll) {
  sel.innerHTML = (withAll ? sel.innerHTML : "") + items.map((i) => `<option value="${i.id}">${i.name_kz}</option>`).join("");
}

/* ---------------------------------------------------------------- canvas line chart */
function lineChart(canvas, series, opts = {}) {
  const dpr = window.devicePixelRatio || 1;
  const W = canvas.clientWidth, H = Number(canvas.dataset.height ||= canvas.getAttribute("height")) || 260;
  canvas.width = W * dpr; canvas.height = H * dpr; canvas.style.height = H + "px";
  const ctx = canvas.getContext("2d"); ctx.scale(dpr, dpr); ctx.clearRect(0, 0, W, H);
  const m = { l: 52, r: 12, t: 10, b: 26 };
  const all = series.flatMap((s) => s.points.flatMap((p) => [p[0], ...p.slice(1)]));
  const xs = series.flatMap((s) => s.points.map((p) => p[0]));
  const ys = series.flatMap((s) => s.points.flatMap((p) => p.slice(1)));
  if (!xs.length) return;
  const x0 = Math.min(...xs), x1 = Math.max(...xs);
  let y0 = Math.min(...ys), y1 = Math.max(...ys); const pad = (y1 - y0) * 0.08 || 1; y0 -= pad; y1 += pad;
  const X = (x) => m.l + ((x - x0) / (x1 - x0 || 1)) * (W - m.l - m.r);
  const Y = (y) => H - m.b - ((y - y0) / (y1 - y0 || 1)) * (H - m.t - m.b);
  ctx.font = "11px system-ui"; ctx.fillStyle = css("--muted"); ctx.strokeStyle = css("--line"); ctx.lineWidth = 1;
  for (let i = 0; i <= 4; i++) {
    const v = y0 + ((y1 - y0) * i) / 4, y = Y(v);
    ctx.beginPath(); ctx.moveTo(m.l, y); ctx.lineTo(W - m.r, y); ctx.stroke();
    ctx.textAlign = "right"; ctx.fillText(opts.yFmt ? opts.yFmt(v) : nf(v, 0), m.l - 6, y + 4);
  }
  for (let i = 0; i <= 4; i++) {
    const v = x0 + ((x1 - x0) * i) / 4; ctx.textAlign = i === 0 ? "left" : i === 4 ? "right" : "center";
    ctx.fillText(opts.xFmt ? opts.xFmt(v) : String(v), X(v), H - 8);
  }
  for (const s of series) {
    const col = css(s.color);
    if (s.band) {
      ctx.fillStyle = col; ctx.globalAlpha = 0.15; ctx.beginPath();
      s.points.forEach((p, i) => (i ? ctx.lineTo(X(p[0]), Y(p[2])) : ctx.moveTo(X(p[0]), Y(p[2]))));
      [...s.points].reverse().forEach((p) => ctx.lineTo(X(p[0]), Y(p[1])));
      ctx.closePath(); ctx.fill(); ctx.globalAlpha = 1; continue;
    }
    ctx.strokeStyle = col; ctx.lineWidth = s.width || 2; ctx.setLineDash(s.dash || []);
    ctx.beginPath(); s.points.forEach((p, i) => (i ? ctx.lineTo(X(p[0]), Y(p[1])) : ctx.moveTo(X(p[0]), Y(p[1])))); ctx.stroke();
    ctx.setLineDash([]);
    if (s.dots) s.points.forEach((p) => { ctx.fillStyle = col; ctx.beginPath(); ctx.arc(X(p[0]), Y(p[1]), 3, 0, 7); ctx.fill(); });
  }
}
const dateFmt = (t) => new Date(t).toISOString().slice(0, 10);
const legend = (el, items) => (el.innerHTML = items.map(([c, l]) => `<span><i style="background:${css(c)}"></i>${l}</span>`).join(""));

/* ---------------------------------------------------------------- CSS bars */
function bars(el, rows, { signed = false, unit = "", digits = 1 } = {}) {
  const max = Math.max(...rows.map((r) => Math.abs(r.value)), 1e-9);
  el.innerHTML = rows.map((r) => {
    const w = (Math.abs(r.value) / max) * (signed ? 50 : 100);
    const fill = signed
      ? `<div class="mid"></div><div class="fill ${r.value >= 0 ? "pos" : "neg"}" style="${r.value >= 0 ? "left:50%" : `left:${50 - w}%`};width:${w}%"></div>`
      : `<div class="fill" style="left:0;width:${w}%"></div>`;
    return `<div class="row"><span>${r.label}</span><div class="track">${fill}</div><span class="val">${r.value > 0 && signed ? "+" : ""}${nf(r.value, digits)}${unit}</span></div>`;
  }).join("");
}

/* ---------------------------------------------------------------- tabs */
$("#tabs").addEventListener("click", (e) => {
  const b = e.target.closest("button[data-tab]"); if (!b) return;
  document.querySelectorAll(".tabs button").forEach((x) => x.classList.toggle("active", x === b));
  document.querySelectorAll(".panel").forEach((p) => p.classList.toggle("active", p.id === b.dataset.tab));
  const t = b.dataset.tab;
  $("h1").textContent=b.textContent;
  $("#city").hidden=t!=="dashboard";
  window.scrollTo(0,0); if (!state.loaded[t]) { state.loaded[t] = true; loaders[t] && loaders[t](); }
  else if (t === "dashboard") loaders.dashChart();
  else if (t === "forecast") $("#fGo").click(); else if (t === "analytics") loaders.season();
});

const guard = (fn) => async (...a) => { try { notice(""); await fn(...a); } catch (e) { notice("Қате: " + e.message); } };

/* ---------------------------------------------------------------- sections */
const loaders = {
  dashboard(){
    fillSelect($("#city"),state.cities);
    fillSelect($("#dashProduct"),state.products);
    $("#city").onchange=$("#dashProduct").onchange=loaders.dashChart;
    $("#period").onclick=e=>{
      if(!e.target.dataset.n)return;
      $("#period .on").classList.remove("on");
      e.target.classList.add("on");
      loaders.dashChart();
    };
    $("#basket").onclick=()=>{
      $("#bCity").value=$("#city").value;
      const loaded=state.loaded.budget;
      $('[data-tab="budget"]').click();
      if(loaded) $("#bGo").click();
    };
    $("#all").onclick=()=>{
      $("#fCity").value=$("#city").value;
      $("#fProduct").value=$("#dashProduct").value;
      $("#fHorizon").value=4;
      $("#fModel").value="Direct";
      $('[data-tab="forecast"]').click();
    };
    loaders.dashChart();
  },
  dashChart(){
    const {paths,history}=state.data, prefix=$("#city").value+"_",id=$("#dashProduct").value;
    const change=(a,b)=>`<span class="chip ${a>b?'rose':a<b?'green':''}">${a>b?'↗ +':a<b?'↘ ':''}${nf((a/b-1)*100,1)}%</span>`;
    let total=0;
    const rows=state.products.map(({id:p,name_kz})=>{
      const list=history[prefix+p],now=list.at(-1).price,old=list.at(-2).price;
      total+=now;
      const vals=list.slice(-13).map(x=>x.price),lo=Math.min(...vals);
      const points=vals.map((v,i)=>[i*8,25-22*(v-lo)/(Math.max(...vals)-lo||1)].join(',')).join(' ');
      return `<tr><td><button data-product="${p}">${name_kz}</button></td><td><b>${nf(now)} ₸</b></td><td>${change(now,old)}</td><td><svg width="99" height="28"><polyline fill="none" stroke="${now>vals[0]?'#de8153':'#059577'}" stroke-width="2" stroke-linejoin="round" points="${points}"/></svg></td><td>${nf(paths[prefix+p][3].price,1)} ₸</td></tr>`;
    });
    $("#market").innerHTML='<table class="tbl"><tr><th>Өнім</th><th>Баға / кг</th><th>Апталық өзгеріс</th><th>3 ай</th><th>4 аптадан кейін</th></tr>'+rows.join('')+'</table>';
    $("#market").onclick=e=>{
      if(!e.target.dataset.product)return;
      $("#dashProduct").value=e.target.dataset.product;
      loaders.dashChart();window.scrollTo(0,0);
    };
    $("#cost").textContent=nf(total)+" ₸";
    const hist=history[prefix+id].slice(-Number($("#period .on").dataset.n)),j=hist.length-1;
    $("#spot").innerHTML=`<strong>${hist[j].price} ₸</strong> / кг  ${change(hist[j].price,hist[j-1].price)} <small>бір аптада</small>`;
    const data=hist.concat(paths[prefix+id].slice(0,4)),prices=data.map(d=>d.price);
    const plot=$("#plot"),w=plot.clientWidth,h=182;
    const low=Math.min(...prices),high=Math.max(...prices),step=Math.max(1,Math.ceil((high-low)/4));
    const X=i=>36+(w-56)*i/(data.length-1),Y=v=>h-(v-low)*(h-14)/(4*step);
    const xy=prices.map((p,i)=>X(i)+','+Y(p));
    let svg='<defs><linearGradient id="wash" x2="0" y2="1"><stop stop-color="#14ab85" stop-opacity=".22"/><stop offset="1" stop-color="#14ab85" stop-opacity="0"/></linearGradient></defs>';
    for(let k=0;k<5;k++){
      let p=low+k*step;
      svg+=`<path stroke="#e4ebe9" stroke-dasharray="4 4" d="M36 ${Y(p)} H${w-18}"/><text x="0" y="${Y(p)+4}">${p}</text>`;
    }
    const labels=w<450?3:6;
    for(let k=0;k<labels;k++){
      const i=Math.round(k*(data.length-1)/(labels-1));
      svg+=`<text x="${X(i)}" text-anchor="middle" y="207">${data[i].date.slice(5).split('-').reverse().join('.')}</text>`;
    }
    svg+=`<polygon fill="url(#wash)" points="36,182 ${xy.slice(0,j+1).join(' ')} ${X(j)},182"/>
    <polyline stroke-linejoin="round" stroke-width="2.8" stroke="#008d70" fill="none" points="${xy.slice(0,j+1).join(' ')}"/>
    <polyline stroke-dasharray="5 4" stroke-width="2.6" stroke="#e98a36" fill="none" points="${xy.slice(j).join(' ')}"/>`;
    data.forEach((d,i)=>{
      if(i>=j)svg+=`<circle cx="${X(i)}" cy="${Y(d.price)}" r="${i===j?5:3.6}" stroke="white" stroke-width="1.6" fill="${i===j?'#008d70':'#e98a36'}"/>`;
    });
    plot.innerHTML=`<svg role="img" aria-label="Апталық баға графигі" width="100%" height="215">${svg}</svg><output hidden></output>`;
    const tip=$("output",plot);
    plot.onpointermove=e=>{
      const i=Math.min(data.length-1,Math.max(0,Math.round((e.clientX-plot.getBoundingClientRect().left-36)/(w-56)*(data.length-1))));
      tip.hidden=false;tip.style.left=Math.min(w-145,Math.max(X(i)-60,0))+'px';
      tip.textContent=data[i].date+' · '+nf(prices[i],1)+' ₸';
    };
    plot.onpointerleave=()=>tip.hidden=true;
  },
  async forecast() {
    $("#fGo").onclick = guard(async () => {
      const btn = $("#fGo"); btn.disabled = true;
      try {
        const city = $("#fCity").value, product = $("#fProduct").value;
        const [res, hist] = await Promise.all([
          api("/predict", { city, product, horizon: +$("#fHorizon").value, model: $("#fModel").value }),
          api(`/history?city=${city}&product=${product}&weeks=26`),
        ]);
        const last = res.forecast[res.forecast.length - 1];
        const diff = last.price - res.last_price;
        $("#fSummary").innerHTML =
          `<p class="big">${nf(last.price,2)} ₸/кг <small>(${last.date})</small></p>` +
          `<p>Қазіргі баға ${nf(res.last_price)} ₸ → ${res.horizon} аптадан кейін <b class="${diff > 0 ? "up" : "down"}">${diff > 0 ? "+" : ""}${nf(diff,2)} ₸ (${nf((diff / res.last_price) * 100, 1)}%)</b>. Модель: ${res.model}.</p>`;
        const H = hist.points.map((p) => [Date.parse(p.date), p.price]);
        const F = [[H[H.length - 1][0], res.last_price], ...res.forecast.map((f) => [Date.parse(f.date), f.price])];
        const B = [[H[H.length - 1][0], res.last_price, res.last_price], ...res.forecast.map((f) => [Date.parse(f.date), f.low, f.high])];
        lineChart($("#fChart"), [
          { points: B, color: "--c2", band: true },
          { points: H, color: "--c1" },
          { points: F, color: "--c2", dash: [6, 4], dots: true },
        ], { xFmt: dateFmt });
        legend($("#fLegend"), [["--c1", "Тарих"], ["--c2", "Болжам"]]);
        $("#fTable").innerHTML = `<table class="tbl"><thead><tr><th>Күні</th><th>Болжам, ₸</th><th>Төмен</th><th>Жоғары</th></tr></thead><tbody>` +
          res.forecast.map((f) => `<tr><td>${f.date}</td><td>${nf(f.price,2)}</td><td>${nf(f.low,2)}</td><td>${nf(f.high,2)}</td></tr>`).join("") + "</tbody></table>";
        $("#fNote").textContent = res.interval_note;
      } finally { btn.disabled = false; }
    });
    $("#fGo").click();
  },

  budget() {
    const rows = state.products.map(p => [p.id,1]);
    $("#bTable tbody").innerHTML = rows.map(([p]) =>
      `<tr data-p="${p}"><td>${kz(state.products, p)}</td><td><input type="number" min="0" step="0.5" value="1"></td><td class="u">—</td><td class="c">—</td></tr>`).join("");
    $("#bGo").onclick = guard(async () => {
      const items = [...document.querySelectorAll("#bTable tbody tr")].map((tr) => ({ product: tr.dataset.p, kg: +tr.querySelector("input").value || 0 }));
      const r = await api("/budget", { city: $("#bCity").value, budget: +$("#bBudget").value, items, weeks_ahead: +$("#bWeeks").value });
      r.items.forEach((it) => {
        const tr = $(`#bTable tr[data-p="${it.product}"]`);
        tr.querySelector(".u").textContent = nf(it.unit_price, 0); tr.querySelector(".c").textContent = nf(it.cost) + " ₸";
      });
      const d = r.delta_vs_now;
      $("#bResult").innerHTML =
        `<div class="kpi"><span>Жалпы болжамды шығын</span><b>${nf(r.total)} ₸</b></div>` +
        `<div class="kpi ${r.status}"><span>Бюджет қалдығы</span><b>${nf(r.remaining)} ₸</b></div>` +
        (r.weeks_ahead ? `<div class="kpi"><span>Қазіргі бағамен салыстырғанда</span><b class="${d > 0 ? "up" : "down"}">${d > 0 ? "+" : ""}${nf(d)} ₸</b></div>` : "") +
        `<div class="kpi ${r.status}"><span>Нәтиже</span><b style="font-size:15px">${r.message_kz}</b></div>`;
    });
    $("#bGo").click();
  },

  async xai() {
    $("#xModel").onchange=()=>{
      $("#xh").disabled=$("#xModel").value!=="Direct";
      if($("#xh").disabled) $("#xh").value=1;
    };
    $("#xGo").onclick = guard(async () => {
      const r = await api("/explain", { city: $("#xCity").value, product: $("#xProduct").value, model: $("#xModel").value,horizon:+$("#xh").value });
      $("#xSummary").innerHTML = r.summary_kz.map((s) => `<p>${s}</p>`).join("") + `<p class="hint">Әдіс: ${r.method}</p>`;
      bars($("#xLocal"), r.contributions.map((c) => ({ label: c.label_kz, value: c.value })), { signed: true, unit: " ₸" });
      $("#globalTitle").textContent=r.model==="Direct"?"Орташа абсолют үлес, ₸":r.global_importance.length?"Permutation MAE, ₸":"Жалпы талдау Ridge үшін қолжетімді";
      bars($("#xGlobal"), r.global_importance.map((c) => ({ label: c.label_kz, value: c.importance })), { digits: 2 });
      $("#xNote").textContent = r.disclaimer_kz;
    });
    $("#xGo").click();
  },

  lab() {
    $("#scores").innerHTML='<h3>Direct · мерзім бойынша тест нәтижесі</h3><p>MAE — орташа абсолют қате, ₸/кг. Қамту үлесі нақты бағаның есептелген аралыққа қанша рет түскенін көрсетеді.</p><a href="/reports/direct_backtest.csv">Тест болжамдары ↓</a> · <a href="/reports/segments.csv">Қала мен өнім бойынша қателер ↓</a><div class="scroll"><table class="tbl"><tr><th>Апта</th><th>Әдіс</th><th>Үлгі саны</th><th>Соңғы баға MAE</th><th>Direct MAE</th><th>MAPE</th><th>Қамту</th></tr>'+state.data.scores.map(x=>`<tr><td>${x.h}</td><td>${x.method==='macro'?'CatBoost + макро':x.method==='local'?'CatBoost':x.method} × ${x.weight}</td><td>${x.n}</td><td>${nf(x.last,2)}</td><td>${nf(x.test_mae,2)}</td><td>${nf(x.mape,2)}%</td><td>${nf(x.coverage*100,1)}%</td></tr>`).join('')+'</table></div>';
    const m = state.metrics, r = m.results, names = Object.keys(r);
    $("#labTable").innerHTML = `<table class="tbl"><thead><tr><th>Модель</th><th>Val MAE</th><th>Test MAE, ₸</th><th>Test MAPE, %</th><th>MAE vs naive</th><th>Параметрлер</th></tr></thead><tbody>` +
      names.map((n) => `<tr class="${n === m.best_model ? "best" : ""}"><td>${n}${n === m.best_model ? " ★" : ""}</td><td>${nf(r[n].val_mae, 2)}</td><td>${nf(r[n].test_mae, 2)}</td><td>${nf(r[n].test_mape, 2)}</td><td>${n === "Naive Baseline" ? "—" : nf(r[n].mae_improvement_vs_naive_pct, 1) + "%"}</td><td style="text-align:left;font-size:12px">${JSON.stringify(r[n].params)}</td></tr>`).join("") + "</tbody></table>";
    $("#labNote").textContent = `★ = validation MAE бойынша таңдалған модель. ${m.selection_note} Test-те ең жақсысы: ${m.best_model_on_test}.`;
    bars($("#labBars"), names.map((n) => ({ label: n, value: r[n].test_mae })), { unit: " ₸", digits: 2 });
    const s = m.split;
    $("#labSplit").innerHTML = `<table class="tbl"><thead><tr><th>Жиын</th><th>Апта</th><th>Жол</th><th>Кезең</th></tr></thead><tbody>` +
      Object.entries(s).map(([k, v]) => `<tr><td>${k}</td><td>${v.weeks}</td><td>${v.rows}</td><td style="font-size:12px">${v.from} → ${v.to}</td></tr>`).join("") + "</tbody></table>";
  },

  explorer() {
    const load = guard(async () => {
      const q = new URLSearchParams({ limit: 25, offset: state.offset });
      if ($("#eCity").value) q.set("city", $("#eCity").value);
      if ($("#eProduct").value) q.set("product", $("#eProduct").value);
      const r = await api("/dataset?" + q);
      $("#ePrev").disabled=!r.offset; $("#eNext").disabled=r.offset+r.limit>=r.total;
      $("#eInfo").textContent = `Барлығы: ${nf(r.total)} жазба · көрсетілген: ${r.offset + 1}–${Math.min(r.offset + r.limit, r.total)}`;
      $("#eTable tbody").innerHTML = r.rows.map((x) => `<tr><td>${x.date}</td><td>${kz(state.cities, x.city)}</td><td>${kz(state.products, x.product)}</td><td>${nf(x.price)}</td></tr>`).join("");
    });
    const reset = () => { state.offset = 0; load(); };
    $("#eCity").onchange = reset; $("#eProduct").onchange = reset;
    $("#ePrev").onclick = () => { state.offset = Math.max(0, state.offset - 25); load(); };
    $("#eNext").onclick = () => { state.offset += 25; load(); };
    load();
  },

  analytics() {
    const a = state.analytics;
    $("#aCities").innerHTML = `<table class="tbl"><thead><tr><th>Өнім</th>${state.cities.map((c) => `<th>${c.name_kz}</th>`).join("")}</tr></thead><tbody>` +
      state.products.map((p) => `<tr><td>${p.name_kz}</td>${state.cities.map((c) => `<td>${nf(a.avg_price[p.id][c.id])}</td>`).join("")}</tr>`).join("") + "</tbody></table>";
    bars($("#aYoy"), state.products.filter((p) => a.yoy_pct[p.id] != null).map((p) => ({ label: p.name_kz, value: a.yoy_pct[p.id] })), { signed: true, unit: "%" });
    loaders.season();
  },
  season() {
    const a = state.analytics;
    lineChart($("#aSeason"), state.products.map((p, i) => ({
      color: PALETTE[i], dots: true,
      points: a.seasonality[p.id].map((v, k) => [k + 1, v]).filter((q) => Number.isFinite(q[1])),
    })), { xFmt: (v) => ["", "Қаң", "Ақп", "Нау", "Сәу", "Мам", "Мау", "Шіл", "Там", "Қыр", "Қаз", "Қар", "Жел"][Math.round(v)] || "", yFmt: (v) => v.toFixed(2) });
    legend($("#aSeasonLegend"), state.products.map((p, i) => [PALETTE[i], p.name_kz]));
  },
};

/* ---------------------------------------------------------------- init */
(async function init() {
  try {
    const [health, cities, products, metrics, analytics] = await Promise.all([
      api("/health"), api("/cities"), api("/products"), api("/metrics"), api("/analytics"),
    ]);
    Object.assign(state, { cities, products, metrics, analytics });
    const badge = $("#sourceBadge"), ds = health.data_source || {};
    badge.textContent = ds.is_synthetic ? "DEMO: синтетикалық деректер" : "Дереккөз: stat.gov.kz";
    badge.classList.toggle("demo", !!ds.is_synthetic);
    if (ds.is_synthetic) notice("Назар аударыңыз: бұл DEMO режимі — бағалар нақты емес, синтетикалық. Нақты деректер үшін data/raw қалтасына stat.gov.kz файлдарын салып, моделді қайта оқытыңыз (README).");
    ["#fCity", "#bCity", "#xCity"].forEach((s) => fillSelect($(s), cities));
    ["#fProduct", "#xProduct"].forEach((s) => fillSelect($(s), products));
    fillSelect($("#eCity"), cities, true); fillSelect($("#eProduct"), products, true);
    const models = ["Direct", ...Object.keys(metrics.results).slice(1)];
    ["#fModel", "#xModel"].forEach((s) => {
      $(s).innerHTML = models.map((n) => `<option ${n === health.best_model ? "selected" : ""}>${n}</option>`).join("");
    });
    state.data=await api("/overview");
    $("#date").textContent="Дерек күні  ·  "+health.last_date.split("-").reverse().join(".");
    setupExtended(await api("/reports/extended/summary.json"));
    state.loaded.extended=true;
    $("#tabs").inert=false;
    state.loaded.dashboard = true; loaders.dashboard();
    window.addEventListener("resize", () => { loaders.dashChart && state.analytics && document.querySelector("#dashboard.active") && loaders.dashChart(); });
  } catch (e) {
    notice("Backend-ке қосылу мүмкін емес: " + e.message + ". Сервер іске қосылғанын тексеріңіз: uvicorn backend.main:app --port 8000");
  }
})();
function menu(open) {
  $("#tabs").classList.toggle("open",open);
  $("#toggle").setAttribute("aria-expanded",String(open));
}
$("#toggle").onclick=()=>menu(!$("#tabs").classList.contains("open"));
$("#tabs").addEventListener("click",()=>menu(false));
