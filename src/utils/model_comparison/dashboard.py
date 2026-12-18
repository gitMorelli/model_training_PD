"""Offline comparison table. Embed aggregate metrics and varying YAML settings."""
import json


def write_dashboard(out, board, horizons, note, split, metric, band, windows, matrix, selected, relative):
    payload = dict(rows=json.loads(board.to_json(orient="records")), times=horizons, note=note,
                   windows=windows, parameters=matrix, selected=selected, relative=relative,
                   split=split, onset=f"sustained_{metric}_{band}")
    data = json.dumps(payload, allow_nan=False).replace("<", "\\u003c")
    (out/"report.html").write_text(PAGE.replace("PAYLOAD", data), encoding="utf-8")


PAGE = r"""<!doctype html><html lang="en"><meta charset="utf-8">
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
#parameters{max-height:55vh}#parameters td{white-space:normal;min-width:145px;max-width:350px;overflow-wrap:anywhere}
#parameters td:first-child{min-width:230px;font-weight:600}
#parameters th{cursor:default}#parameters td.changed{background:#d7efe9;color:#134940}
#parameters td.varies{background:#fff0ce;color:#78481a}
#parameters td.base{background:#dfebf7}
</style><h1>Prediagnostic model comparison</h1><p id="note"></p>
<section><label>Reference<select id="reference"></select></label><label>Group<select id="group"></select></label><label>YAML<select id="yaml"></select></label>
<label>Change units<select id="units"><option value="absolute">Absolute</option>
<option value="percent">Relative (%)</option></select></label>
<label>Measure<select id="mode"><option value="AP">Average precision</option>
<option value="delta">Change vs reference</option>
<option value="prevalence">Prevalence</option></select></label></section>
<fieldset id="exclude"><strong>Exclude groups</strong></fieldset>
<fieldset id="times"><strong>Cutoff (years)</strong></fieldset>
<small>Click a heading to sort. Select a model to see all changes. The score uses the fixed ranking horizons.
Blue indicates higher values, red indicates a decrease from the reference. Relative changes use each cutoff’s reference value. A zero denominator gives a dash.</small>
<p id="details" aria-live="polite"></p><article><table><thead></thead><tbody></tbody></table></article>
<h2>Training parameters</h2>
<section><label>Compare<select id="scope"><option value="groups">Groups</option>
<option value="runs">Individual models</option></select></label>
<label>Parameter filter<input id="search" type="search" placeholder="e.g. dropout"></label></section>
<p id="guide"></p>
<article id="parameters"><table><thead id="phead"></thead><tbody id="pbody"></tbody></table></article>
<script>
const data=PAYLOAD;
const el=id=>document.getElementById(id);
let sort='score',ascending=false;
el('note').textContent=data.split+' · '+data.note;
function options(id,values){
  el(id).replaceChildren(new Option('All',''));
  for(const name of new Set(values)) el(id).add(new Option(name,name));
}
const excluded=new Set();
let included=data.rows;
function filtered(){
  return included.filter(r=>!el('group').value||r.config_group===el('group').value);
}
function refresh(){
  options('yaml',filtered().map(r=>r.config));
  draw();
}
const byRun=new Map(data.rows.map(row=>[row.run,row]));
const reference=el('reference');
const units=el('units');
units.value=data.relative?'percent':'absolute';
const percent=()=>units.value==='percent';
function formatChange(value){
  if(value==null)return '—';
  return percent()?value.toFixed(2)+'%':value.toFixed(3);
}
function applyExclusions(){
  included=data.rows.filter(r=>!excluded.has(r.config_group));
  const previous=reference.value||'';
  reference.replaceChildren(new Option('Config 0 within each YAML',''));
  for(const r of included)reference.add(new Option(r.short+' · '+r.run,r.run));
  reference.value=included.some(r=>r.run===previous)?previous:'';
  const scores=included.map(r=>r.score).filter(v=>v!=null).sort((a,b)=>b-a);
  for(const r of included)r.rank=r.score==null?null:1+scores.indexOf(r.score);
  const group=el('group').value;
  options('group',included.map(r=>r.config_group));
  if(included.some(r=>r.config_group===group))el('group').value=group;
  options('yaml',filtered().map(r=>r.config));
  updateReference();
}
function mean(values){
  if(!values.length || values.some(x=>x==null))return null;
  return values.reduce((a,b)=>a+b,0)/values.length;
}
function updateReference(){
  for(const r of included){
    r.reference=reference.value||r.local_reference;
    const ref=byRun.get(r.reference);
    for(const t of data.times){
      const a=r['AP@'+t], b=ref?.['AP@'+t];
      let change=null;
      if(a!=null && b!=null && !(percent() && b===0)){
        change=percent()?100*(a-b)/b:a-b;
      }
      r['delta@'+t]=change;
    }
    const selected=data.windows.Selection.map(t=>r['delta@'+t]);
    r.mean_delta=mean(selected);
    r.worst_delta=r.mean_delta==null?null:Math.min(...selected);
    const own=data.parameters[r.run], base=data.parameters[r.reference];
    let detail='YAML comparison unavailable';
    if(own && base){
      detail=Object.keys(own).filter(k=>own[k]!==base[k])
        .map(k=>k+' '+base[k]+' → '+own[k]).join(' · ')||'Same YAML settings';
    }
    r.label=r.short+' · '+(r.run===r.reference?'Reference':detail);
  }
  draw();
}
function renderParameters(rows){
  const groups=el('scope').value==='groups';
  const columns=new Map();
  if(!groups && reference.value)columns.set(reference.value,[byRun.get(reference.value)]);
  for(const row of rows){
    const id=groups?row.config_group:row.run;
    if(!columns.has(id))columns.set(id,[]);
    if(!columns.get(id).includes(row))columns.get(id).push(row);
  }
  const header=document.createElement('tr');
  for(const label of ['Parameter',...Array.from(columns,([id,models])=>groups?id:models[0].short)]){
    const th=document.createElement('th');
    th.textContent=label;
    header.append(th);
  }
  el('phead').replaceChildren(header);
  const body=el('pbody');
  body.replaceChildren();
  const keys=Object.keys(Object.values(data.parameters)[0]||{});
  const search=el('search').value.toLowerCase();
  let total=0;
  for(const key of keys){
    if(!key.toLowerCase().includes(search))continue;
    const values=rows.map(r=>data.parameters[r.run]?.[key]).filter(v=>v!=null);
    const changed=r=>data.parameters[r.run] && data.parameters[r.reference] &&
      data.parameters[r.run][key]!==data.parameters[r.reference][key];
    if(new Set(values).size<2 && !rows.some(changed))continue;
    total++;
    const tr=body.insertRow();
    tr.insertCell().textContent=key;
    for(const [id,models] of columns){
      const cell=tr.insertCell();
      const counts=new Map();
      for(const r of models){
        const value=data.parameters[r.run]?.[key]??'—';
        counts.set(value,(counts.get(value)||0)+1);
      }
      cell.textContent=Array.from(counts,([value,n])=>groups?value+' × '+n:value).join(' · ');
      if(groups && counts.size>1)cell.className='varies';
      else if(!groups && id===models[0].reference)cell.className='base';
      else if(models.some(changed))cell.className='changed';
      cell.title=models.map(r=>r.short+' · '+(data.parameters[r.run]?.[key]??'—')).join('\n');
    }
  }
  const missing=rows.filter(r=>!data.parameters[r.run]).length;
  el('guide').textContent=total+' varying YAML parameters. '+(groups?
    'Values × run count. Amber marks variation within a group. Green marks a difference from the reference. Hover for individual settings.':
    'Blue marks a reference. Green marks changes from the reference.')+
    (missing?' Missing YAML settings for '+missing+' runs.':'');
}
function describe(r){
  const intervals=Object.entries(data.windows).map(([name,times])=>{
    const value=mean(times.map(t=>r['delta@'+t]));
    return name+' '+formatChange(value);
  });
  el('details').textContent=r.label+' · '+r.run+' · '+data.onset+' = '+(r[data.onset]??'—')
    +(intervals.length?' · Mean ΔAP '+intervals.join(' · '):'');
}
function draw(){
  const mode=el('mode').value;
  const times=[...document.querySelectorAll('#times input:checked')].map(x=>x.value);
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
  else el('details').textContent='Include a group to view its models.';
  renderParameters(rows);
  const max=Math.max(.001,...included.flatMap(r=>data.times.map(t=>Math.abs(r[mode+'@'+t]||0))));
  for(const r of rows){
    const tr=body.insertRow();
    tr.onclick=()=>describe(r);
    fields.forEach((k,i)=>{
      const cell=tr.insertCell(),v=r[k];
      const isChange=i===3||i===4||(i>=5 && mode==='delta');
      cell.textContent=isChange?formatChange(v):v==null?'—':i<2?v:v.toFixed(3);
      cell.title=r.label;
      if(i>=5 && v!=null){
        const scale=Math.abs(v)/max;
        cell.style.background='rgba('+(v<0?'180,55,33':'5,93,136')+','+scale+')';
        if(scale>.62)cell.style.color='white';
        const t=times[i-5];
        cell.title+=' · prevalence '+(r['prevalence@'+t]??'—');
      }
    });
  }
}
for(const t of data.times){
  const label=document.createElement('label'), box=document.createElement('input');
  box.type='checkbox';box.value=t;box.checked=true;box.onchange=draw;
  label.append(box,t==='inf'?'All':t);el('times').append(label);
}
for(const group of new Set(data.rows.map(r=>r.config_group))){
  const label=document.createElement('label'), box=document.createElement('input');
  box.type='checkbox';
  box.onchange=()=>{
    if(box.checked)excluded.add(group);
    else excluded.delete(group);
    applyExclusions();
  };
  label.append(box,group);
  el('exclude').append(label);
}
units.onchange=updateReference;
reference.onchange=updateReference;
el('scope').onchange=draw;
el('search').oninput=draw;

el('group').onchange=refresh;el('yaml').onchange=draw;el('mode').onchange=draw;
applyExclusions();
reference.value=data.selected;
updateReference();
</script></html>"""
