"""Offline comparison table. Only aggregate values are embedded."""
import json


def write_dashboard(out, board, horizons, note, split, metric, band, effects):
    payload = dict(rows=json.loads(board.to_json(orient="records")), times=horizons, note=note,
                   effects=json.loads(effects.to_json(orient="records")),
                   split=split, onset=f"sustained_{metric}_{band}")
    data = json.dumps(payload, allow_nan=False).replace("<", "\\u003c")
    (out/"report.html").write_text(PAGE.replace("PAYLOAD", data), encoding="utf-8")


PAGE = """<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Prediagnostic model comparison</title>
<style>
body{font:15px system-ui;color:#162f3d;background:#f5f7f7;margin:3vw}
h1{font-size:clamp(22px,3vw,34px);letter-spacing:-.04em;margin-bottom:8px}
p{max-width:90ch;line-height:1.55}section,fieldset{display:flex;gap:12px;flex-wrap:wrap;align-items:end}
select,button{padding:9px;border:1px solid #c2cece;border-radius:6px;background:white;color:inherit;font:inherit}
select{display:block;margin-top:5px;max-width:80vw}fieldset{border:0;padding:14px 0}
input{accent-color:#086879}article{max-height:68vh;overflow:auto;background:white;border:1px solid #dae2e3}
table{width:100%;border-spacing:0;font-variant-numeric:tabular-nums;font-size:14px}
th,td{text-align:right;padding:10px;white-space:nowrap;border-bottom:1px solid #e4e9ec}
th{position:sticky;top:0;background:#153444;color:white;cursor:pointer;z-index:2}
td:first-child,th:first-child{text-align:left;position:sticky;left:0;z-index:1}
td:first-child{background:white;cursor:pointer}th:first-child{z-index:3}
tr:hover td:first-child{background:#e5f1ee}small{display:block;color:#4f656d;margin-top:5px}
#details{overflow-wrap:anywhere;white-space:pre-wrap;line-height:1.55}
</style><h1>Prediagnostic model comparison</h1><p id="note"></p>
<section><label>Group<select id="group"></select></label><label>YAML<select id="yaml"></select></label>
<label>Measure<select id="mode"><option value="AP">Average precision</option>
<option value="delta">Change vs config 0</option><option value="n">Eligible IDs</option>
<option value="prevalence">Prevalence</option></select></label></section>
<fieldset id="times"><strong>Cutoff (years)</strong></fieldset>
<small>Click a heading to sort. Select a model to see all changes. The score uses the fixed ranking horizons.
Blue indicates higher values, red indicates a decrease from C0. A dash means unavailable.</small>
<p id="details" aria-live="polite"></p><article><table><thead></thead><tbody></tbody></table></article>
<script>
const data=PAYLOAD;
const el=id=>document.getElementById(id);
let sort='score',ascending=false;
el('note').textContent=data.split+' · '+data.note;
function options(id,values){
  el(id).replaceChildren(new Option('All',''));
  for(const name of new Set(values)) el(id).add(new Option(name,name));
}
function filtered(){
  return data.rows.filter(r=>!el('group').value||r.config_group===el('group').value);
}
function refresh(){
  options('yaml',filtered().map(r=>r.config));
  draw();
}
function describe(r){
  const intervals=data.effects.filter(e=>e.run===r.run && e.low!=null)
    .map(e=>e.window+' '+e.delta.toFixed(3)+' ['+e.low.toFixed(3)+', '+e.high.toFixed(3)+']');
  el('details').textContent=r.label+' · '+r.run+' · '+data.onset+' = '+(r[data.onset]??'—')
    +(intervals.length?' · Paired ΔAP [95% CI] '+intervals.join(' · '):'');
}
function draw(){
  const mode=el('mode').value;
  const times=[...document.querySelectorAll('input:checked')].map(x=>x.value);
  const fields=['short','rank','score','mean_delta','worst_delta',...times.map(t=>mode+'@'+t)];
  if(!fields.includes(sort)){sort='score';ascending=false}
  const labels=['Model','Rank','Score','Mean Δ','Worst Δ',...times.map(t=>t==='inf'?'All':t)];
  const header=document.createElement('tr');
  fields.forEach((k,i)=>{
    const th=document.createElement('th');
    th.textContent=labels[i]+(sort===k?(ascending?' ↑':' ↓'):'');
    th.onclick=()=>{ascending=sort===k?!ascending:k==='rank'||k==='short';sort=k;draw()};
    header.append(th);
  });
  document.querySelector('thead').replaceChildren(header);
  const body=document.querySelector('tbody');
  body.replaceChildren();
  const rows=filtered().filter(r=>!el('yaml').value||r.config===el('yaml').value);
  rows.sort((a,b)=>{
    if(a[sort]==null||b[sort]==null)return Number(a[sort]==null)-Number(b[sort]==null);
    const diff=sort==='short'?a.short.localeCompare(b.short):a[sort]-b[sort];
    return ascending?diff:-diff;
  });
  if(rows.length)describe(rows[0]);
  const max=Math.max(.001,...data.rows.flatMap(r=>data.times.map(t=>Math.abs(r[mode+'@'+t]||0))));
  for(const r of rows){
    const tr=body.insertRow();
    tr.onclick=()=>describe(r);
    fields.forEach((k,i)=>{
      const cell=tr.insertCell(),v=r[k];
      cell.textContent=v==null?'—':i<2||k.startsWith('n@')?v:v.toFixed(3);
      cell.title=r.label;
      if(i>=5 && v!=null){
        const scale=Math.abs(v)/max;
        cell.style.background='rgba('+(v<0?'180,55,33':'5,93,136')+','+scale+')';
        if(scale>.62)cell.style.color='white';
        const t=times[i-5];
        cell.title+=' · IDs '+(r['n@'+t]??'—')+' · prevalence '+(r['prevalence@'+t]??'—');
      }
    });
  }
}
for(const t of data.times){
  const label=document.createElement('label'), box=document.createElement('input');
  box.type='checkbox';box.value=t;box.checked=true;box.onchange=draw;
  label.append(box,t==='inf'?'All':t);el('times').append(label);
}
options('group',data.rows.map(r=>r.config_group));
el('group').onchange=refresh;el('yaml').onchange=draw;el('mode').onchange=draw;
refresh();
</script></html>"""
