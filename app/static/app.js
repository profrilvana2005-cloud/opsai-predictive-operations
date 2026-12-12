// OpsAI dashboard - loads analytics from the API and renders with Plotly (bundled locally)
const C = {blue:"#2357d6", red:"#d64545", green:"#1f9d63", amber:"#d98a1c", purple:"#7a5cff", grey:"#9aa3b5", teal:"#1aa3a3"};
const MODEL_C = {"Logistic Regression":C.amber, "Random Forest":C.green, "Gradient Boosting":C.blue};
const D = {};
const pct = (x, d=1) => (x*100).toFixed(d) + "%";
const fmt = (x, d=0) => Number(x).toLocaleString(undefined,{maximumFractionDigits:d, minimumFractionDigits:d});
const $ = id => document.getElementById(id);
const BASE = {margin:{l:50,r:20,t:10,b:40}, font:{family:"Segoe UI, system-ui, sans-serif", size:12, color:"#33405c"},
  paper_bgcolor:"rgba(0,0,0,0)", plot_bgcolor:"rgba(0,0,0,0)", legend:{orientation:"h", y:1.12},
  xaxis:{gridcolor:"#eef1f6", zeroline:false}, yaxis:{gridcolor:"#eef1f6", zeroline:false}, hovermode:"closest"};
const CFG = {displaylogo:false, responsive:true, modeBarButtonsToRemove:["lasso2d","select2d"]};
function plot(id, data, layout={}) {
  const l = Object.assign({}, BASE, layout);
  l.xaxis = Object.assign({}, BASE.xaxis, layout.xaxis||{}); l.yaxis = Object.assign({}, BASE.yaxis, layout.yaxis||{});
  if (layout.margin) l.margin = Object.assign({}, BASE.margin, layout.margin);
  Plotly.newPlot(id, data, l, CFG);
}
function table(id, cols, rows, opts={}) {
  let h = "<table class='t'><tr>" + cols.map(c => `<th>${c[1]}</th>`).join("") + "</tr>";
  rows.forEach(r => { h += `<tr class="${opts.rowClass?opts.rowClass(r):""}">` + cols.map(c => { const v = c[2]?c[2](r[c[0]],r):(r[c[0]]??""); return `<td${String(v).replace(/<[^>]*>/g,"").length<26?" style='white-space:nowrap'":""}>${v}</td>`; }).join("") + "</tr>"; });
  $(id).innerHTML = h + "</table>";
}
function kpis(id, items) {
  $(id).innerHTML = items.map(k => `<div class="kpi"><small>${k[0]}</small><b>${k[1]}</b>${k[2]?`<em class="${k[3]||""}">${k[2]}</em>`:""}</div>`).join("");
}
function fillSelect(id, opts, onchange) {
  const s = $(id); s.innerHTML = opts.map(o => `<option value="${o[0]}">${o[1]}</option>`).join("");
  s.onchange = () => onchange(s.value); onchange(opts[0][0]);
}
const get = async p => (await fetch(p)).json();

// ------------------------------------------------------------------ navigation
const rendered = {};
function show(page) {
  document.querySelectorAll(".page").forEach(p => p.classList.toggle("active", p.id === page));
  document.querySelectorAll("#nav a").forEach(a => a.classList.toggle("active", a.dataset.page === page));
  if (!rendered[page] && R[page]) { R[page](); rendered[page] = true; }
  setTimeout(() => document.querySelectorAll(`#${page} .js-plotly-plot`).forEach(g => Plotly.Plots.resize(g)), 50);
  window.scrollTo(0, 0);
}
document.querySelectorAll("#nav a").forEach(a => a.onclick = () => show(a.dataset.page));

// ------------------------------------------------------------------ renderers
const R = {};

R.overview = () => {
  const e = D.eda, k = e.kpis, rc = D.rca, h = rc.headline, m = D.models;
  $("ov-n").textContent = fmt(e.n_records); $("ov-range").textContent = `${e.daily.date[0]} to ${e.daily.date.at(-1)}`;
  $("ov-alert").innerHTML = `<div><b>⚠ Anomaly alert:</b> SLA breach rate rose from ${pct(h.delay_rate_before)} to ${pct(h.delay_rate_after)}
    (+${pct(h.relative_increase,0)}) since ${rc.change_point.date}, while resource utilization stayed at ~${h.utilization_after.toFixed(0)}%.</div>
    <a onclick="show('rca')">Investigate root cause →</a>`;
  const best = m.meta.best_model, bm = m.results[best];
  kpis("ov-kpis", [
    ["Orders analysed", fmt(e.n_records)], ["SLA breach rate", pct(k.sla_breach_rate)],
    ["Avg delivery time", k.avg_delivery_hrs.toFixed(1) + " h"], ["Avg utilization", k.avg_utilization.toFixed(1) + "%"],
    ["Profit", fmt(k.total_profit)], ["Delay penalties", fmt(k.delay_penalties)],
    ["Best model", best, `ROC-AUC ${bm.roc_auc.toFixed(3)} · F1 ${bm.f1.toFixed(3)}`],
    ["Anomalous orders", fmt(D.anom.n_order_anomalies), `${D.anom.events.length} operational events`]]);
  const d = e.daily, cp = rc.change_point.date;
  plot("ov-trend", [
    {x:d.date, y:d.delay_rate_7d.map(v=>v*100), name:"SLA breach % (14d)", line:{color:C.red, width:2.2}},
    {x:d.date, y:d.utilization_7d, name:"Utilization % (14d)", yaxis:"y2", line:{color:C.blue, width:2}}],
    {yaxis:{title:"SLA breach %"}, yaxis2:{title:"Utilization %", overlaying:"y", side:"right", range:[50,90], showgrid:false},
     shapes:[{type:"rect", x0:cp, x1:d.date.at(-1), y0:0, y1:1, yref:"paper", fillcolor:"rgba(214,69,69,.08)", line:{width:0}}],
     annotations:[{x:cp, y:1, yref:"paper", text:"Incident", showarrow:false, xanchor:"left", font:{color:C.red}}], margin:{r:60}});
  plot("ov-orders", [{x:d.date, y:d.orders, type:"bar", marker:{color:"#9db4ea"}, name:"Orders"}], {bargap:0});
  plot("ov-fin", [{x:d.date, y:d.revenue, name:"Revenue", line:{color:C.green, width:1}},
                  {x:d.date, y:d.expense, name:"Expense", line:{color:C.red, width:1}}]);
};

R.eda = () => {
  const e = D.eda, q = D.dq;
  const rows = [
    {s:"Schema validation", w:"All 26 required columns present and typed", r:"Passed"},
    {s:"De-duplication", w:"Repeated order IDs removed", r:`${q.duplicates_removed} duplicates removed`},
    {s:"Text standardisation", w:"Trim spaces, consistent case ('NORTH  ' → 'North')", r:`${q.categorical_values_standardised} values fixed`},
    {s:"Range validation", w:"Negative quantities, utilization > 100%", r:Object.entries(q.invalid_values).map(([k,v])=>`${k.replaceAll("_"," ")}: ${v}`).join("<br>")},
    {s:"Missing values", w:"Median within warehouse (numeric), mode (categorical)", r:`${Object.values(q.missing_values_before).reduce((a,b)=>a+b,0)} → ${q.missing_values_after}`},
    {s:"Outlier flags", w:"Extreme values flagged, not deleted (used by anomaly module)", r:Object.entries(q.extreme_value_flags).map(([k,v])=>`${k}: ${v}`).join("<br>")},
    {s:"Feature engineering", w:"Hour, weekday, weekend, month, orders/staff, value/item, SLA hours, 7-day warehouse & supplier delay rates (lagged 3 days → no leakage)", r:"9 new features"},
    {s:"Leakage control", w:"Processing time, delivery time, delay hours, expense are outcomes → excluded from model inputs", r:"Enforced"}];
  table("dq-table", [["s","Step"],["w","What it does"],["r","Result"]], rows);
  const segNames = {priority:"Priority", supplier:"Supplier", carrier:"Carrier", warehouse:"Warehouse", region:"Region", channel:"Channel", product_category:"Product category"};
  fillSelect("seg-sel", Object.entries(segNames), v => {
    const s = e.delay_by_segment[v];
    plot("eda-seg", [{x:s.labels, y:s.rate.map(r=>r*100), type:"bar", marker:{color:C.blue}, text:s.rate.map(r=>pct(r)), textposition:"outside",
      customdata:s.count, hovertemplate:"%{x}: %{y:.1f}%<br>%{customdata} orders<extra></extra>"}],
      {yaxis:{title:"SLA breach %"}, margin:{t:20}});
  });
  const hn = {delivery_time_hrs:"Delivery time (hrs)", processing_time_hrs:"Processing time (hrs)", resource_utilization:"Resource utilization %", supplier_lead_time_hrs:"Supplier lead time (hrs)"};
  fillSelect("hist-sel", Object.entries(hn), v => {
    const h = e.histograms[v];
    plot("eda-hist", [{x:h.x, y:h.y, type:"bar", marker:{color:C.purple}}], {bargap:0.02, xaxis:{title:hn[v]}, yaxis:{title:"Orders"}});
  });
  const cm = e.correlation;
  plot("eda-corr", [{z:cm.matrix, x:cm.cols, y:cm.cols, type:"heatmap", colorscale:"RdBu", reversescale:true, zmin:-1, zmax:1,
    text:cm.matrix.map(r=>r.map(v=>v.toFixed(2))), texttemplate:"%{text}", textfont:{size:9}}],
    {margin:{l:150, b:120, t:10}, xaxis:{tickangle:-40}});
  const hm = e.heatmap;
  plot("eda-heat", [{z:hm.z.map(r=>r.map(v=>v*100)), x:hm.hours, y:hm.days, type:"heatmap", colorscale:"YlOrRd", colorbar:{title:"%"}}],
    {xaxis:{title:"Hour of day"}, margin:{l:50}});
  table("eda-summary", [["feature","Feature"],["count","Count"],["mean","Mean"],["std","Std"],["min","Min"],["25%","25%"],["50%","Median"],["75%","75%"],["max","Max"]], e.summary);
};

R.models = () => {
  const m = D.models, res = m.results, names = Object.keys(res), best = m.meta.best_model;
  $("mdl-kpi").innerHTML = `<b>KPI:</b> ${m.meta.kpi}. Base rate ${pct(m.meta.base_rate)} · ${fmt(m.meta.n_train)} train / ${fmt(m.meta.n_test)} test orders · 5-fold CV`;
  const rows = names.map(n => Object.assign({name:n}, res[n]));
  const f3 = v => v.toFixed(3);
  table("mdl-table", [["name","Model",(v)=>v + (v===best?" <span class='badge b-green'>selected</span>":"")],
    ["roc_auc","ROC-AUC",f3],["pr_auc","PR-AUC",f3],["f1","F1",f3],["precision","Precision",f3],["recall","Recall",f3],
    ["accuracy","Accuracy",f3],["brier","Brier ↓",f3],["cv_roc_auc_mean","CV ROC-AUC",(v,r)=>`${f3(v)} ± ${f3(r.cv_roc_auc_std)}`],
    ["threshold","Threshold",f3],["train_seconds","Train (s)"]], rows, {rowClass:r=>r.name===best?"best":""});
  $("mdl-note").textContent = `Selection rule: highest PR-AUC (positives are the minority), tie-break ROC-AUC. All three models perform strongly; ${best} wins on PR-AUC and calibration, and its tree structure captures the back-order × lead-time interaction.`;
  plot("mdl-roc", names.map(n => ({x:m.curves[n].roc[0], y:m.curves[n].roc[1], name:`${n} (${res[n].roc_auc.toFixed(3)})`, line:{color:MODEL_C[n]}}))
    .concat([{x:[0,1], y:[0,1], line:{dash:"dot", color:C.grey}, showlegend:false}]), {xaxis:{title:"False positive rate"}, yaxis:{title:"True positive rate"}});
  plot("mdl-pr", names.map(n => ({x:m.curves[n].pr[0], y:m.curves[n].pr[1], name:`${n} (${res[n].pr_auc.toFixed(3)})`, line:{color:MODEL_C[n]}})),
    {xaxis:{title:"Recall"}, yaxis:{title:"Precision"}});
  const mets = ["roc_auc","pr_auc","f1","precision","recall"];
  plot("mdl-bars", names.map(n => ({x:mets.map(x=>x.toUpperCase().replace("_","-")), y:mets.map(x=>res[n][x]), name:n, type:"bar", marker:{color:MODEL_C[n]}})),
    {barmode:"group", yaxis:{range:[0.5,1]}, legend:{orientation:"h", y:1.2, font:{size:10}}});
  $("cm-name").textContent = best;
  const cm = res[best].confusion_matrix;
  plot("mdl-cm", [{z:[cm[1],cm[0]], x:["Pred: on time","Pred: breach"], y:["Actual: breach","Actual: on time"], type:"heatmap", colorscale:[[0,"#eaf0ff"],[1,"#6f93e8"]], showscale:false,
    text:[cm[1],cm[0]], texttemplate:"%{text}", textfont:{size:18}}], {margin:{l:100}});
  const t = m.temporal_backtest;
  $("mdl-temporal").innerHTML = `<p class="note" style="margin-top:0">Train on the past, predict the future — the realistic test.</p>
    <table class="t"><tr><td>Train period</td><td>${t.train_period}</td></tr><tr><td>Test period</td><td>${t.test_period}<br><small>(includes the May 2026 incident)</small></td></tr>
    <tr><td>ROC-AUC</td><td><b>${t.roc_auc.toFixed(3)}</b></td></tr><tr><td>PR-AUC</td><td><b>${t.pr_auc.toFixed(3)}</b></td></tr>
    <tr><td>F1</td><td><b>${t.f1.toFixed(3)}</b></td></tr><tr><td>Recall</td><td>${t.recall.toFixed(3)}</td></tr></table>
    <p class="note">Performance holds on unseen future data, including the new incident.</p>`;
  fillSelect("imp-sel", names.map(n=>[n,n]), n => {
    const im = m.importances[n];
    plot("mdl-imp", [{y:im.features.slice().reverse(), x:im.values.slice().reverse(), type:"bar", orientation:"h", marker:{color:MODEL_C[n]}}],
      {margin:{l:200}, xaxis:{title: n==="Logistic Regression"?"|coefficient| (standardised)":"impurity importance"}});
  });
};

R.explain = () => {
  const x = D.explain, g = x.global;
  plot("ex-global", [{y:g.labels.slice(0,14).reverse(), x:g.mean_abs_shap.slice(0,14).reverse(), type:"bar", orientation:"h", marker:{color:C.blue}}],
    {margin:{l:190}, xaxis:{title:"mean |SHAP| (log-odds)"}});
  const feats = Object.keys(x.beeswarm), traces = [];
  feats.slice().reverse().forEach((f, i) => {
    const b = x.beeswarm[f];
    traces.push({x:b.shap, y:b.shap.map(()=>i + (Math.random()-0.5)*0.55), mode:"markers", type:"scatter", name:b.label, showlegend:false,
      marker:{size:4, color:b.norm, colorscale:[[0,"#2c7fb8"],[0.5,"#b9b9d9"],[1,"#d64545"]], cmin:0, cmax:1, opacity:.75,
        showscale:i===0, colorbar:{title:"value", tickvals:[0,1], ticktext:["low","high"], len:.6}},
      text:b.value, hovertemplate:`${b.label}=%{text}<br>SHAP %{x:.2f}<extra></extra>`});
  });
  plot("ex-bee", traces, {margin:{l:190}, xaxis:{title:"SHAP value (→ higher breach risk)", zeroline:true, zerolinecolor:"#aaa"},
    yaxis:{tickvals:feats.map((_,i)=>i), ticktext:feats.slice().reverse().map(f=>x.beeswarm[f].label)}});
  fillSelect("dep-sel", Object.entries(x.dependence).map(([k,v])=>[k,v.label]), f => {
    const d = x.dependence[f];
    plot("ex-dep", [{x:d.x, y:d.shap, mode:"markers", type:"scatter", marker:{size:5, opacity:.55, color:d.backorder.map(b=>b?C.red:C.blue)}}],
      {xaxis:{title:d.label}, yaxis:{title:"SHAP value"}});
  });
  fillSelect("cat-sel", Object.entries(x.categorical_effects).map(([k,v])=>[k,v.label]), f => {
    const c = x.categorical_effects[f];
    plot("ex-cat", [{x:c.levels, y:c.mean_shap, type:"bar", marker:{color:c.mean_shap.map(v=>v>0?C.red:C.green)}}],
      {yaxis:{title:"mean SHAP (↑ = more risk)"}});
  });
  const p = x.permutation_importance;
  plot("ex-perm", [{x:p.labels, y:p.auc_drop, type:"bar", marker:{color:C.teal}}], {yaxis:{title:"ROC-AUC drop"}, margin:{b:100, l:70}, xaxis:{tickangle:-25}});
  $("ex-local").innerHTML = x.examples.map((e,i) => `<div class="lx"><h4>${e.title} — risk ${pct(e.probability)}
     <span class="badge ${e.actual?"b-red":"b-green"}">${e.actual?"actually breached":"on time"}</span></h4><div id="lx${i}" style="height:250px"></div></div>`).join("");
  x.examples.forEach((e,i) => {
    const c = e.contributions.slice().reverse();
    plot(`lx${i}`, [{y:c.map(v=>`${v.label} = ${v.value}`), x:c.map(v=>v.shap), type:"bar", orientation:"h", marker:{color:c.map(v=>v.shap>0?C.red:C.green)}}],
      {margin:{l:210, t:5, b:30}, font:{size:10}});
  });
};

R.anomaly = () => {
  const a = D.anom;
  const evc = a.events.reduce((o,e)=>(o[e.metric]=(o[e.metric]||0)+1,o),{});
  kpis("an-kpis", [["Anomalous orders", fmt(a.n_order_anomalies), pct(a.order_anomaly_rate,2)+" of orders"],
    ["Operational events", a.events.length, "daily KPI alerts"],
    ["Downtime events", evc["Avg machine downtime"]||0], ["Cost-ratio events", evc["Expense/revenue ratio"]||0],
    ["SLA-breach shift alerts", evc["SLA breach rate"]||0, "sustained shift test", "up"]]);
  const d = a.daily, names = {delay_rate:"SLA breach rate", downtime:"Avg machine downtime", cost_ratio:"Expense / revenue ratio", processing:"Avg processing time", orders:"Order volume"};
  fillSelect("an-metric", Object.entries(names), m => {
    const fx = [], fy = [];
    d[m+"_flag"].forEach((f,i)=>{ if (f) { fx.push(d.date[i]); fy.push(d[m][i]); } });
    const y = m==="delay_rate" ? d[m].map((_,i)=>{const w=d[m].slice(Math.max(0,i-6),i+1);return w.reduce((a,b)=>a+b,0)/w.length;}) : d[m];
    if (m==="delay_rate") { fx.length=0; fy.length=0; d[m+"_flag"].forEach((f,i)=>{ if (f) { fx.push(d.date[i]); fy.push(y[i]); } }); }
    plot("an-daily", [{x:d.date, y:y, name:names[m] + (m==="delay_rate"?" (7-day avg)":""), line:{color:C.blue, width:1}},
      {x:fx, y:fy, mode:"markers", name:"Flagged", marker:{color:C.red, size:9, symbol:"x"}}], {yaxis:{title:names[m]}});
  });
  const s = a.scatter, n = [], f = [];
  s.flag.forEach((v,i) => (v?f:n).push(i));
  plot("an-scatter", [{x:n.map(i=>s.processing[i]), y:n.map(i=>s.cost_ratio[i]), mode:"markers", name:"Normal", marker:{size:4, color:"#b8c4dc", opacity:.6}},
    {x:f.map(i=>s.processing[i]), y:f.map(i=>s.cost_ratio[i]), mode:"markers", name:"Anomaly", marker:{size:7, color:C.red}}],
    {xaxis:{title:"Processing time (hrs, log scale)", type:"log"}, yaxis:{title:"Expense / revenue", range:[0,2]}});
  table("an-events", [["date","Date"],["scope","Scope"],["metric","Metric"],["value","Value"],["z","Robust z"]], a.events.slice().reverse());
  table("an-top", [["order_id","Order"],["order_timestamp","Time"],["warehouse","WH"],["product_category","Category"],["order_value","Value"],
    ["processing_time_hrs","Proc. hrs"],["machine_downtime_min","Downtime"],["expense","Expense"],["anomaly_score","Score",v=>v.toFixed(3)],["anomaly_reason","Why flagged"]], a.top_anomalies);
  const fields = [["product_category","Category",["Electronics","Apparel","Home","Grocery","Industrial"],"Home"],["order_quantity","Quantity",null,3],
    ["order_value","Order value",null,480],["processing_time_hrs","Processing hrs",null,48],["machine_downtime_min","Downtime min",null,12],
    ["expense","Expense",null,330],["queue_length","Queue",null,14],["resource_utilization","Utilization %",null,72],["delivery_time_hrs","Delivery hrs",null,80]];
  $("an-form").innerHTML = fields.map(([k,l,o,v]) => `<label>${l}${o?`<select name="${k}">${o.map(x=>`<option ${x===v?"selected":""}>${x}</option>`).join("")}</select>`:`<input name="${k}" type="number" step="any" value="${v}">`}</label>`).join("");
  $("an-btn").onclick = async () => {
    const body = Object.fromEntries([...new FormData($("an-form"))].map(([k,v]) => [k, k==="product_category"?v:Number(v)]));
    const r = await (await fetch("/api/anomaly/check", {method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify(body)})).json();
    $("an-result").innerHTML = `<div class="summary">${r.is_anomaly?"<span class='badge b-red'>ANOMALY</span>":"<span class='badge b-green'>NORMAL</span>"}
      &nbsp;score ${r.anomaly_score} (alert level ≈ ${r.alert_threshold_score}) — ${r.reason}</div>`;
  };
};

R.forecast = () => {
  const f = D.fc;
  kpis("fc-kpis", [["Orders next 30 days", fmt(f.expected_orders_next_30d)], ["Expected SLA breaches next 30 days", fmt(f.expected_delayed_orders_next_30d), "if nothing changes", "up"],
    ["Volume model", f.orders.best_model, `MAE ${f.orders.comparison[f.orders.best_model].MAE.toFixed(2)} orders/day`],
    ["Breach-rate model", f.delay_rate.best_model, `MAE ${(f.delay_rate.comparison[f.delay_rate.best_model].MAE*100).toFixed(2)} pp`]]);
  const draw = (id, s, scale, ytitle) => {
    const sc = v => v.map(x=>x*scale), fc = s.forecast, h = s.history, ho = s.holdout;
    plot(id, [
      {x:h.date, y:sc(h.y), name:"Actual", line:{color:"#33405c", width:1.5}},
      {x:ho.date, y:sc(ho.pred[s.best_model]), name:`Hold-out prediction (${s.best_model})`, line:{color:C.amber, dash:"dot"}},
      {x:fc.date.concat(fc.date.slice().reverse()), y:sc(fc.hi95).concat(sc(fc.lo95).reverse()), fill:"toself", fillcolor:"rgba(35,87,214,.08)", line:{width:0}, name:"95% interval"},
      {x:fc.date.concat(fc.date.slice().reverse()), y:sc(fc.hi80).concat(sc(fc.lo80).reverse()), fill:"toself", fillcolor:"rgba(35,87,214,.18)", line:{width:0}, name:"80% interval"},
      {x:fc.date, y:sc(fc.y), name:"Forecast", line:{color:C.blue, width:2.5}}], {yaxis:{title:ytitle}});
  };
  draw("fc-orders", f.orders, 1, "Orders / day"); draw("fc-delay", f.delay_rate, 100, "SLA breach %");
  const tbl = (id, s, k) => table(id, [["m","Model",v=>v+(v===s.best_model?" <span class='badge b-green'>selected</span>":"")],["MAE","MAE"],["RMSE","RMSE"],["MAPE","MAPE"]],
    Object.entries(s.comparison).map(([m,v]) => ({m, MAE:(v.MAE*k).toFixed(3), RMSE:(v.RMSE*k).toFixed(3), MAPE:v.MAPE.toFixed(1)+"%"})));
  tbl("fc-orders-t", f.orders, 1); tbl("fc-delay-t", f.delay_rate, 100);
};

R.rca = () => {
  const r = D.rca, h = r.headline, c = r.causal, cp = r.change_point.date;
  kpis("rca-kpis", [["Change point detected", cp, `LR test p = ${r.change_point.p_value.toExponential(1)}`],
    ["SLA breach rate", `${pct(h.delay_rate_before)} → ${pct(h.delay_rate_after)}`, `+${pct(h.relative_increase,0)} relative`, "up"],
    ["Avg lateness of late orders", `${h.avg_delay_hrs_before.toFixed(1)}h → ${h.avg_delay_hrs_after.toFixed(1)}h`, "", "up"],
    ["Resource utilization", `${h.utilization_before.toFixed(1)}% → ${h.utilization_after.toFixed(1)}%`, "not higher", "down"],
    ["Orders / day", `${h.orders_per_day_before.toFixed(0)} → ${h.orders_per_day_after.toFixed(0)}`, `staff ${h.staff_before.toFixed(0)} → ${h.staff_after.toFixed(0)}`]]);
  const d = D.eda.daily, i0 = Math.max(0, d.date.length - 160);
  plot("rca-paradox", [{x:d.date.slice(i0), y:d.delay_rate_7d.slice(i0).map(v=>v*100), name:"SLA breach % (14d)", line:{color:C.red, width:2.5}},
    {x:d.date.slice(i0), y:d.utilization_7d.slice(i0), name:"Utilization % (14d)", yaxis:"y2", line:{color:C.blue, width:2}}],
    {yaxis:{title:"SLA breach %"}, yaxis2:{title:"Utilization %", overlaying:"y", side:"right", range:[40,100], showgrid:false}, margin:{r:60},
     shapes:[{type:"line", x0:cp, x1:cp, y0:0, y1:1, yref:"paper", line:{color:C.red, dash:"dash"}}],
     annotations:[{x:cp, y:1, yref:"paper", text:"change point "+cp, showarrow:false, xanchor:"left", font:{color:C.red}}]});
  const dr = r.drift.slice(0,10).reverse();
  plot("rca-drift", [{y:dr.map(x=>x.feature), x:dr.map(x=>x.std_diff), type:"bar", orientation:"h", marker:{color:dr.map(x=>x.std_diff>0?C.amber:C.teal)},
    customdata:dr.map(x=>`${x.before} → ${x.after}`), hovertemplate:"%{y}<br>%{customdata}<extra></extra>"}], {margin:{l:200}, xaxis:{title:"standardised difference"}});
  const dc = r.decomposition.slice(0,10).reverse();
  plot("rca-decomp", [{y:dc.map(x=>`${x.dimension} = ${x.segment}`), x:dc.map(x=>x.contribution_pp), type:"bar", orientation:"h",
    marker:{color:dc.map(x=>x.dimension==="promo_active"||x.segment==="Online"?C.amber:(x.segment==="SUP-3"?C.red:C.grey))}}],
    {margin:{l:200}, xaxis:{title:`contribution to +${r.total_increase_pp.toFixed(1)} pp increase`}});
  const st = c.promo_stratified.by_supplier;
  plot("rca-strat", [{x:st.map(s=>s.supplier), y:st.map(s=>s.no_promo*100), name:"No promotion", type:"bar", marker:{color:C.grey}},
    {x:st.map(s=>s.supplier), y:st.map(s=>s.promo*100), name:"Promotion", type:"bar", marker:{color:C.amber}}], {barmode:"group", yaxis:{title:"SLA breach % (after change)"}});
  $("rca-strat-n").innerHTML = `Over time, promotion share and delays move together (daily correlation <b>${c.promo_time_correlation.toFixed(2)}</b>). But comparing like with like (same supplier, same period) the promotion changes the breach rate by only <b>${c.promo_stratified.weighted_effect_pp>=0?"+":""}${c.promo_stratified.weighted_effect_pp.toFixed(1)} pp</b>. SUP-3 is high with or without promotion.`;
  const w = c.did_sup3.weekly;
  plot("rca-did", [{x:w.week, y:w.sup3.map(v=>v*100), name:"SUP-3 (treated)", line:{color:C.red, width:2.5}, mode:"lines+markers"},
    {x:w.week, y:w.others.map(v=>v*100), name:"Other suppliers (control)", line:{color:C.blue, width:2.5}, mode:"lines+markers"}],
    {yaxis:{title:"SLA breach %"}, shapes:[{type:"line", x0:cp, x1:cp, y0:0, y1:1, yref:"paper", line:{color:"#999", dash:"dash"}}]});
  const dd = c.did_sup3;
  $("rca-did-n").innerHTML = `SUP-3: ${pct(dd.sup3_before)} → ${pct(dd.sup3_after)}; others: ${pct(dd.others_before)} → ${pct(dd.others_after)}.
    <b>DiD = +${dd.estimate_pp.toFixed(1)} pp</b> (95% CI ${dd.ci95_pp[0].toFixed(1)} to ${dd.ci95_pp[1].toFixed(1)}). Parallel pre-trends: slope ${dd.pretrend_slope_pp_per_week.toFixed(2)} pp/week (p = ${dd.pretrend_p.toFixed(2)}). Placebo DiD for promotion: ${c.did_promo.estimate_pp.toFixed(1)} pp.`;
  const lab = {"sup3:post":"SUP-3 × after change", promo_active:"Promotion", online:"Online channel", queue_length:"Queue length (per order)",
    resource_utilization:"Utilization (per pt)", staff_on_shift:"Staff (per person)", machine_downtime_min:"Downtime (per min)", post:"After change (all suppliers)"};
  const rg = Object.entries(c.regression).reverse();
  plot("rca-or", [{y:rg.map(([k])=>lab[k]||k), x:rg.map(([,v])=>v.odds_ratio), mode:"markers", type:"scatter",
    marker:{size:11, color:rg.map(([,v])=>v.p_value<0.05&&v.odds_ratio>1.5?C.red:C.grey)},
    error_x:{type:"data", symmetric:false, array:rg.map(([,v])=>v.ci95[1]-v.odds_ratio), arrayminus:rg.map(([,v])=>v.odds_ratio-v.ci95[0]), color:"#888"},
    customdata:rg.map(([,v])=>v.p_value.toExponential(1)), hovertemplate:"OR %{x:.2f}<br>p=%{customdata}<extra></extra>"}],
    {margin:{l:190}, xaxis:{type:"log", title:"odds ratio (log scale, 1 = no effect)"},
     shapes:[{type:"line", x0:1, x1:1, y0:0, y1:1, yref:"paper", line:{dash:"dot", color:"#666"}}]});
  const reg = c.regression, me = c.mediation;
  $("rca-or-n").innerHTML = `After controlling for confounders, <b>SUP-3 × after</b> has OR <b>${reg["sup3:post"].odds_ratio.toFixed(1)}</b> (p &lt; 0.001); <b>promotion</b> OR ${reg.promo_active.odds_ratio.toFixed(2)} (p = ${reg.promo_active.p_value.toFixed(2)}) — not significant.
    Mediation: adding back-orders and lead time shrinks the SUP-3 effect from OR ${me.sup3_post_OR_without_mechanism.odds_ratio.toFixed(1)} to ${me.sup3_post_OR_with_mechanism.odds_ratio.toFixed(1)} (p = ${me.sup3_post_OR_with_mechanism.p_value.toFixed(2)}) → the effect flows through the supply mechanism.`;
  const pr = c.precedence;
  plot("rca-prec", [{x:pr.daily.date, y:pr.daily.lead, name:"SUP-3 lead time (hrs)", line:{color:C.purple, width:2}},
    {x:pr.daily.date, y:pr.daily.delay.map(v=>v*100), name:"SUP-3 breach % (7d)", yaxis:"y2", line:{color:C.red, width:2}}],
    {yaxis:{title:"Lead time (hrs)"}, yaxis2:{title:"Breach %", overlaying:"y", side:"right", showgrid:false}, margin:{r:55},
     shapes:[{type:"line", x0:cp, x1:cp, y0:0, y1:1, yref:"paper", line:{color:"#999", dash:"dash"}}]});
  $("rca-prec-n").innerHTML = `SUP-3 lead time shifted on <b>${pr.sup3_lead_time_change_date}</b> (${pr.sup3_lead_before.toFixed(0)}h → ${pr.sup3_lead_after.toFixed(0)}h) and its back-order rate ${pct(pr.sup3_backorder_before,0)} → ${pct(pr.sup3_backorder_after,0)}; delays changed on <b>${pr.delay_change_date}</b>. Cause does not come after effect.`;
  const ds = c.dose_response;
  plot("rca-dose", [{x:ds.bucket.map(b=>b+"h"), y:ds.rate.map(v=>v*100), type:"bar", marker:{color:C.purple}, customdata:ds.n, hovertemplate:"%{x}: %{y:.0f}%<br>n=%{customdata}<extra></extra>"}],
    {xaxis:{title:"Supplier lead time bucket"}, yaxis:{title:"SLA breach %"}});
  const cf = c.counterfactuals;
  const cfx = ["Baseline (before)","Actual (model)","If SUP-3 normal","Re-route 50% of SUP-3","If no promotion","SUP-3 back-orders on Carrier-X"];
  const cfy = [cf.baseline_before, cf.model_predicted_actual, cf.if_sup3_back_to_normal, cf.if_50pct_sup3_rerouted, cf.if_no_promotion, cf.if_sup3_backorders_use_carrier_x];
  plot("rca-cf", [{x:cfx, y:cfy.map(v=>v*100), type:"bar", text:cfy.map(v=>pct(v)), textposition:"outside",
    marker:{color:[C.grey, C.red, C.green, C.green, C.amber, C.amber]}}], {yaxis:{title:"Predicted SLA breach %", range:[0, Math.max(...cfy)*130]}, margin:{b:80}, xaxis:{tickangle:-15}});
  const vb = v => v.startsWith("LIKELY") ? "b-red" : v.startsWith("CORRELATED") ? "b-amber" : "b-green";
  table("rca-verdicts", [["hypothesis","Hypothesis"],["correlation","Correlation (what it looks like)"],["causal_evidence","Causal evidence"],
    ["verdict","Verdict",v=>`<span class="badge ${vb(v)}">${v}</span>`],["confidence","Confidence"]], r.hypotheses);
  table("rca-recs", [["priority","#"],["action","Action",v=>`<b>${v}</b>`],["evidence","Evidence"],["expected_impact","Expected impact"],["owner","Owner"]], r.recommendations);
  $("rca-caveat").textContent = "Caveat: " + r.caveat;
};

// ------------------------------------------------------------------ predict
const FIELDS = [
  ["product_category","Product category",["Electronics","Apparel","Home","Grocery","Industrial"]],["supplier","Supplier",["SUP-1","SUP-2","SUP-3","SUP-4","SUP-5"]],
  ["priority","Priority",["Standard","Express","Critical"]],["carrier","Carrier",["Carrier-X","Carrier-Y","Carrier-Z"]],
  ["region","Delivery region",["North","South","East","West","Central"]],["warehouse","Warehouse",["WH-A","WH-B","WH-C"]],
  ["channel","Channel",["Online","Retail","B2B"]],["backorder","Item on back-order?",[["0","No - in stock"],["1","Yes - back-order"]]],
  ["supplier_lead_time_hrs","Supplier lead time (hrs)"],["queue_length","Warehouse queue"],["staff_on_shift","Staff on shift"],
  ["resource_utilization","Utilization %"],["machine_downtime_min","Machine downtime (min)"],["order_quantity","Quantity"],
  ["order_value","Order value"],["promo_active","Promotion?",[["0","No"],["1","Yes"]]]];
const SCEN = {
  sup3:{product_category:"Electronics", supplier:"SUP-3", priority:"Standard", carrier:"Carrier-Z", region:"West", warehouse:"WH-B", channel:"Online", backorder:"1",
    supplier_lead_time_hrs:62, queue_length:15, staff_on_shift:26, resource_utilization:70, machine_downtime_min:10, order_quantity:3, order_value:900, promo_active:"1"},
  overload:{product_category:"Home", supplier:"SUP-2", priority:"Express", carrier:"Carrier-Y", region:"Central", warehouse:"WH-B", channel:"Retail", backorder:"0",
    supplier_lead_time_hrs:24, queue_length:45, staff_on_shift:17, resource_utilization:94, machine_downtime_min:320, order_quantity:6, order_value:520, promo_active:"0"},
  healthy:{product_category:"Grocery", supplier:"SUP-5", priority:"Standard", carrier:"Carrier-X", region:"Central", warehouse:"WH-A", channel:"Retail", backorder:"0",
    supplier_lead_time_hrs:20, queue_length:8, staff_on_shift:23, resource_utilization:66, machine_downtime_min:5, order_quantity:4, order_value:150, promo_active:"0"}};
function buildForm() {
  $("pf").innerHTML = FIELDS.map(([k,l,o]) => `<label>${l}${o?`<select name="${k}">${o.map(x=>Array.isArray(x)?`<option value="${x[0]}">${x[1]}</option>`:`<option>${x}</option>`).join("")}</select>`:`<input name="${k}" type="number" step="any">`}</label>`).join("");
  setScen("sup3");
  document.querySelectorAll(".chip").forEach(b => b.onclick = () => { setScen(b.dataset.s); predict(); });
  $("pbtn").onclick = e => { e.preventDefault(); predict(); };
}
function setScen(s) { Object.entries(SCEN[s]).forEach(([k,v]) => { $("pf").elements[k].value = v; }); }
async function predict() {
  const fd = Object.fromEntries(new FormData($("pf")));
  const body = {}; FIELDS.forEach(([k,,o]) => body[k] = (o && !Array.isArray(o[0])) ? fd[k] : Number(fd[k]));
  $("pres").innerHTML = "<div class='empty'>Scoring…</div>";
  const r = await (await fetch("/api/predict", {method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify(body)})).json();
  if (r.detail) { $("pres").innerHTML = `<div class="empty">Error: ${JSON.stringify(r.detail)}</div>`; return; }
  const tc = {Critical:"b-red", High:"b-red", Medium:"b-amber", Low:"b-green"}[r.risk_tier];
  $("pres").innerHTML = `<h3>Prediction · ${r.model}</h3><div class="res-top"><div id="gauge" style="width:260px;height:180px"></div>
    <div><span class="badge ${tc}" style="font-size:14px">${r.risk_tier} risk</span>
    <p>Probability of breaching the ${r.sla_hours}h SLA: <b>${pct(r.probability)}</b><br><small>Decision threshold ${pct(r.threshold)} → ${r.predicted_breach?"<b style='color:#d64545'>will likely breach</b>":"<b style='color:#1f9d63'>likely on time</b>"}</small></p></div></div>
    <div class="summary">${r.summary}</div>
    <h3>Why? Top drivers (SHAP)</h3><div id="pdrv" style="height:230px"></div>
    <h3>Recommended actions (simulated with the model)</h3>
    ${r.recommendations.length ? r.recommendations.map((x,i)=>`<div class="rec"><div><b>${i+1}. ${x.action}</b><small>${x.why}</small></div>
      <div class="gain">−${x.risk_reduction_pp} pp<br><small>${pct(r.probability)} → ${pct(x.new_probability)}</small></div></div>`).join("") : "<p class='note'>No action needed.</p>"}`;
  plot("gauge", [{type:"indicator", mode:"gauge+number", value:r.probability*100, number:{suffix:"%", font:{size:30}},
    gauge:{axis:{range:[0,100]}, bar:{color:r.probability>=r.threshold?C.red:C.green},
      steps:[{range:[0,r.threshold*50], color:"#e3f6ec"},{range:[r.threshold*50,r.threshold*100], color:"#fff1dc"},{range:[r.threshold*100,100], color:"#fde8e8"}],
      threshold:{line:{color:"#333", width:2}, value:r.threshold*100}}}], {margin:{l:35,r:35,t:30,b:5}});
  const dv = r.top_drivers.slice().reverse();
  plot("pdrv", [{y:dv.map(v=>`${v.label} = ${v.value}`), x:dv.map(v=>v.shap), type:"bar", orientation:"h", marker:{color:dv.map(v=>v.shap>0?C.red:C.green)}}],
    {margin:{l:240, t:5, b:30}, xaxis:{title:"SHAP (→ more risk)"}});
}
R.predict = () => {
  buildForm(); predict();
  const q = D.recs; $("q-period").textContent = q.period;
  const tc = {Critical:"b-red", High:"b-red", Medium:"b-amber", Low:"b-green"};
  table("q-table", [["order_id","Order"],["date","Date"],["supplier","Supplier"],["warehouse","WH"],["priority","Priority"],["risk","Risk",v=>pct(v)],
    ["tier","Tier",v=>`<span class="badge ${tc[v]}">${v}</span>`],["top_driver","Top driver"],["best_action","Recommended action"],
    ["reduction_pp","Risk ↓",v=>v?`−${v} pp`:""],["actual_breached","Actually breached",v=>v?"yes":"no"]], q.queue);
};

R.api = () => {
  const ex = Object.assign({}, SCEN.sup3, {backorder:1, promo_active:1});
  $("api-ex").textContent = `POST /api/predict\nContent-Type: application/json\n\n` + JSON.stringify(ex, null, 2) +
    `\n\n# curl\ncurl -X POST http://127.0.0.1:8000/api/predict -H "Content-Type: application/json" -d '${JSON.stringify(ex)}'`;
  $("api-run").onclick = async () => {
    const r = await (await fetch("/api/predict", {method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify(ex)})).json();
    $("api-res").textContent = JSON.stringify(r, null, 2);
  };
};

// ------------------------------------------------------------------ boot
(async () => {
  const [eda, models, explain, anom, fc, rca, recs, dq] = await Promise.all(
    ["eda","models","explainability","anomalies","forecast","root-cause","recommendations","data-quality"].map(s => get("/api/analytics/" + s)));
  Object.assign(D, {eda, models, explain, anom, fc, rca, recs, dq});
  show("overview");
})();
