/* Heard standalone FastAPI frontend. Data is rendered with textContent (no HTML injection). */
const $ = id => document.getElementById(id);
const human = n => Number(n).toLocaleString();
let activeIndex = 'kaggle_demo';

function el(tag, cls, text) {
  const node = document.createElement(tag);
  if (cls) node.className = cls;
  if (text !== undefined && text !== null) node.textContent = String(text);
  return node;
}
function showNotice(message, kind='error') {
  const n = $('notice'); n.hidden = !message; n.textContent = message || '';
  n.style.background = kind==='info' ? '#edf5ff' : '#fff4da';
}
async function api(path, options={}) {
  let response;
  try {response = await fetch(path, options);}
  catch { throw new Error('Cannot connect to FastAPI. Check the server terminal.'); }
  let payload;
  try {payload = await response.json();}
  catch {throw new Error(`Server responded with ${response.status}.`);}
  if (!response.ok) {
    let detail = payload.detail || 'Request failed';
    if (Array.isArray(detail)) detail = detail.map(x=>x.msg).join('; ');
    throw new Error(String(detail));
  }
  return payload;
}
function filters() {
  const x = {};
  if ($('firm').value) x.firm = $('firm').value;
  if ($('year').value) x.year = Number($('year').value);
  if ($('employment').value) x.employment_status = $('employment').value;
  if ($('level').value) x.job_level = $('level').value;
  return x;
}
function context() {
  return {index: activeIndex, method: $('method').value, field: $('field').value || null, filters: filters()};
}
function fillSelect(id, items, allLabel) {
  const dropdown = $(id), prior = dropdown.value;
  dropdown.replaceChildren();
  dropdown.append(el('option', '', allLabel));
  dropdown.firstChild.value = '';
  for (const item of items) {const o=el('option','',item);o.value=String(item);dropdown.append(o);}
  if ([...dropdown.options].some(o=>o.value===prior)) dropdown.value=prior;
}
function metric(label, value) {const node=el('div','metric');node.append(el('div','value',value),el('div','meta',label));return node;}
function bars(id, records, labelKey, valueKey) {
  const target=$(id); target.replaceChildren();
  if (!records.length) {target.append(el('p','muted small','No eligible groups to display.'));return;}
  const high=Math.max(...records.map(r=>r[valueKey]),1);
  for(const r of records){
    const row=el('div','barline'), track=el('div','track'), fill=el('div','fill');
    fill.style.width=`${(r[valueKey]/high)*100}%`;track.append(fill);
    row.append(el('span','',r[labelKey]),track,el('span','count',human(r[valueKey])));target.append(row);
  }
}
async function refreshCorpus() {
  showNotice('');
  try {
    const f = await api(`/api/filters?index=${encodeURIComponent(activeIndex)}`);
    fillSelect('firm',f.firms,'All companies');fillSelect('year',f.years,'Any year');
    fillSelect('employment',f.employment_statuses,'All statuses');
    fillSelect('level',f.job_levels,'All levels');
    const d = await api(`/api/overview?index=${encodeURIComponent(activeIndex)}`);
    $('metrics').replaceChildren(metric('Indexed reviews',human(d.n_reviews)),metric('Evidence passages',human(d.n_passages)),metric('Embedding dimensions',String(d.dims)));
    bars('sentiment-chart',d.rating_derived_sentiment,'label','count');
    bars('year-chart',d.reviews_by_year,'year','reviews');
    $('overview-note').textContent=d.note;
  } catch(err) {showNotice(err.message);}
}
function hitCard(hit){
  const card=el('div','hit'), top=el('div','hit-header'), left=el('div');
  left.append(el('strong','',hit.firm || 'Employee feedback'),
              el('div','meta',`${hit.field.toUpperCase()} · ${hit.year || 'Unknown year'} · Review ${hit.review_id}`));
  top.append(left,el('span','pill','Evidence passage'));
  card.append(top, el('p','',hit.text), el('div','meta code',hit.passage_id));
  return card;
}
async function submitForm(formId,resultsId,url,build,render){
  const form=$(formId),target=$(resultsId),button=form.querySelector('button[type="submit"]');
  button.disabled=true;button.textContent='Working…';target.replaceChildren(el('div','empty','Processing request…'));showNotice('');
  try {const response=await api(url,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(build())});
    render(target,response);
  } catch(err) {target.replaceChildren(el('div','empty',err.message));showNotice(err.message);}
  finally {button.disabled=false;button.textContent=({
    'search-form':'Find evidence','ask-form':'Generate cited answer','classify-form':'Classify sentiment'
  })[formId];}
}
function renderSearch(target,data){
  target.replaceChildren();
  if(data.suppressed){target.append(el('div','notice',data.message));return;}
  if(!data.hits.length){target.append(el('div','empty','No review passages were returned. Try a different query or filter.'));return;}
  target.append(el('p','footnote',data.message));
  for(const h of data.hits)target.append(hitCard(h));
}
function renderAsk(target,data){
  target.replaceChildren();
  const pane=el('div','answer-box');
  pane.append(el('h3','',data.refused?'Answer unavailable':'Evidence-backed answer'),el('p','answer',data.answer));
  target.append(pane);
  if(data.refused){target.append(el('p','footnote',`Reason: ${data.reason}`));return;}
  target.append(el('h3','',`Cited evidence (${data.citations.length})`));
  for(const h of data.evidence)target.append(hitCard(h));
  target.append(el('p','footnote',data.warning));
}
function renderClassify(target,data){
  target.replaceChildren();const pane=el('div','answer-box');
  pane.append(el('h3','',data.status==='ok'?'Classification result':'No valid prediction'),
              el('p','answer',data.sentiment || 'Unable to classify'),
              el('p','footnote',data.model_version ? `Model: ${data.model_version}` : ''),
              el('p','footnote',data.warning));
  target.append(pane);
}
function bindUI(){
  document.querySelectorAll('.tab').forEach(tab=>tab.addEventListener('click',()=>{
    document.querySelectorAll('.tab').forEach(t=>t.classList.toggle('active',t===tab));
    document.querySelectorAll('.tab-panel').forEach(p=>p.hidden=(p.id!==`tab-${tab.dataset.tab}`));
    showNotice('');
  }));
  $('corpus').addEventListener('change',e=>{activeIndex=e.target.value;refreshCorpus();});
  $('search-form').addEventListener('submit',e=>{e.preventDefault();submitForm('search-form','search-results','/api/search',
    ()=>({...context(),query:$('search-query').value,k:5}),renderSearch);});
  $('ask-form').addEventListener('submit',e=>{e.preventDefault();submitForm('ask-form','ask-results','/api/ask',
    ()=>({...context(),question:$('ask-question').value,k:5}),renderAsk);});
  $('classify-form').addEventListener('submit',e=>{e.preventDefault();submitForm('classify-form','classify-results','/api/classify',
    ()=>({review:$('review-text').value,review_id:$('review-id').value||null,aspect:$('aspect').value}),renderClassify);});
}
async function init(){
  bindUI();
  try {
    const [h,listing]=await Promise.all([api('/api/health'),api('/api/indexes')]);
    $('health').textContent='API online';
    $('adapter-status').textContent=h.classifier_adapter_present ? (h.classifier_adapter_version || 'LoRA model') + ' adapter detected' : 'LoRA model adapter not found';
    const dropdown=$('corpus');dropdown.replaceChildren();
    for(const corpus of listing.indexes){const opt=el('option','',corpus.label+(corpus.available?'':' (not present)'));opt.value=corpus.id;opt.disabled=!corpus.available;dropdown.append(opt);}
    const chosen=listing.indexes.find(x=>x.available);
    if(!chosen) {showNotice('No saved index available. Make sure you checked out part-b.');return;}
    activeIndex=chosen.id;dropdown.value=chosen.id;
    await refreshCorpus();
  } catch(err){$('health').textContent='API unavailable';$('health').classList.add('offline');showNotice(err.message);}
}
init();
