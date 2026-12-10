import {EMPTY_REVIEW,reviewedCount,canComplete,setDecision,exportReview,regionBounds,filterSlides,splitLabel} from './data.js';
const icons={
 sun:'<circle cx="12" cy="12" r="4"/><path d="M12 2v2m0 16v2M2 12h2m16 0h2M5 5l1.5 1.5m11 11L19 19M5 19l1.5-1.5m11-11L19 5"/>',
 moon:'<path d="M20.5 13.3A8.5 8.5 0 0 1 10.7 3.5a8.5 8.5 0 1 0 9.8 9.8Z"/>',
 grid:'<rect x="3" y="3" width="7" height="7" rx="1.5"/><rect x="14" y="3" width="7" height="7" rx="1.5"/><rect x="3" y="14" width="7" height="7" rx="1.5"/><rect x="14" y="14" width="7" height="7" rx="1.5"/>',
 slides:'<rect x="5" y="3" width="15" height="15" rx="2"/><path d="M16 21H4a2 2 0 0 1-2-2V7"/><path d="M10 8h5M10 12h3"/>',
 scan:'<path d="M8 3H5a2 2 0 0 0-2 2v3m13-5h3a2 2 0 0 1 2 2v3M3 16v3a2 2 0 0 0 2 2h3m13-5v3a2 2 0 0 1-2 2h-3"/><circle cx="12" cy="12" r="4"/>',
 chart:'<path d="M4 3v17h17M8 15v-4m5 4V6m5 9V9"/>',
 file:'<path d="M14 3H6a2 2 0 0 0-2 2v14a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V9Z"/><path d="M14 3v6h6M8 13h8m-8 4h5"/>',
 book:'<path d="M12 5v16m0-16C9 3 6 3 3 4v15c3-1 6-1 9 2 3-3 6-3 9-2V4c-3-1-6-1-9 1Z"/>',
 search:'<circle cx="10.5" cy="10.5" r="6.5"/><path d="m16 16 5 5"/>',
 chevron:'<path d="m9 5 7 7-7 7"/>',down:'<path d="m6 9 6 6 6-6"/>',
 plus:'<path d="M12 5v14M5 12h14"/>',minus:'<path d="M5 12h14"/>',
 download:'<path d="M12 3v12m-5-5 5 5 5-5M4 16v4h16v-4"/>',
 upload:'<path d="M12 16V4m-5 5 5-5 5 5M4 16v4h16v-4"/>',
 check:'<path d="m5 12 4 4L19 6"/>',circlecheck:'<circle cx="12" cy="12" r="9"/><path d="m8 12 3 3 5-6"/>',
 info:'<circle cx="12" cy="12" r="9"/><path d="M12 11v6m0-10v.1"/>',
 help:'<circle cx="12" cy="12" r="9"/><path d="M9.5 9a2.5 2.5 0 0 1 5 .5c0 2-2.5 2-2.5 4M12 17v.1"/>',
 clock:'<circle cx="12" cy="12" r="9"/><path d="M12 7v5l3 2"/>',
 flag:'<path d="M5 21V4m0 0c5-4 9 4 15 0v10c-6 4-10-4-15 0"/>',
 close:'<path d="m6 6 12 12M6 18 18 6"/>',
 settings:'<path d="M4 7h8m4 0h4M4 17h3m4 0h9"/><circle cx="14" cy="7" r="2"/><circle cx="9" cy="17" r="2"/>',
 fit:'<path d="M3 9V3h6m6 0h6v6M3 15v6h6m6 0h6v-6"/>',
 layers:'<path d="m12 3 10 5-10 5L2 8Zm-9 9 9 5 9-5m-18 5 9 5 9-5"/>',
 shield:'<path d="M12 3 4 6v6c0 4 5 8 8 10 3-2 8-6 8-10V6Z"/><path d="m8 12 3 3 5-6"/>',
 spark:'<path d="m12 3 2.5 6.5L21 12l-6.5 2.5L12 21l-2.5-6.5L3 12l6.5-2.5ZM20 2v4m-2-2h4"/>',
 microscope:'<path d="m9 3 6 3-4 8-6-3Zm-3 8-1 2m8 8H3m5-5a5 5 0 0 0 9-3c0-2-1-3-3-4m-4 9v3m-7-5h9"/>',
 menu:'<path d="M4 6h16M4 12h16M4 18h16"/>',
 eye:'<path d="M2 12s4-7 10-7 10 7 10 7-4 7-10 7S2 12 2 12Z"/><circle cx="12" cy="12" r="3"/>',
 folder:'<path d="M3 7V5h6l2 3h10v12H3Z"/>',
 activity:'<path d="M2 12h5l3-8 4 16 3-8h5"/>'
};
const icon=(name,cls='')=>`<svg class="icon ${cls}" viewBox="0 0 24 24" aria-hidden="true">${icons[name]||icons.scan}</svg>`;
const esc=v=>String(v??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const KEY='metaspot-review-v2';
const titles={overview:'Overview',slides:'Slide library',review:'Slide review',experiments:'Experiments',reports:'Review reports',method:'Project guide'};
const label=s=>({greedy:'Greedy',hybrid:'Hybrid',random:'Random',exhaustive:'Exhaustive'}[s]||s);
const reason=s=>({guided:'Coarse-guided',exploration:'Exploration',random:'Uniform random',fallback:'Unmapped fallback',exhaustive:'Exhaustive'}[s]||s);
const pct=(x,d=2)=>`${(100*x).toFixed(d)}%`;
const num=x=>Number(x).toLocaleString('en-US');
const seconds=x=>x==null?'Not benchmarked':`${Number(x).toFixed(2)} s`;
const decisionName=d=>({flagged:'Flagged for review',dismissed:'Dismissed',uncertain:'Needs second look'}[d]||'Not reviewed');
const $=s=>document.querySelector(s);
let library=null,experiments=null,cases=[],activeId=null,analysis=null,selected=null,page='review',query='',splitFilter='all',libraryPage=0,tab='regions',zoom=1,pan={x:0,y:0},listPage=0,viewerObserver,toastTimer,jobActive=false,requestVersion=0,loadMessage='',errorMessage='';
let settings={strategy:'greedy',C:.5,B:.05};
let history={};try{history=JSON.parse(localStorage.getItem(KEY)||'{}')||{};}catch{}
const slide=()=>cases.find(c=>c.id===activeId);
const PAGE_SIZE=24;
const hasSaved=()=>Boolean(slide()?.saved_available);
const current=()=>analysis?history[analysis.analysis_key]?.review||EMPTY_REVIEW():EMPTY_REVIEW();
const selectedRegion=()=>analysis?.regions.find(r=>r.patch_id===selected);
const statusFor=c=>Object.values(history).some(x=>x.analysis?.slide_id===c.id&&x.review?.complete)?'Review recorded':'Available';
const url=(path,params={})=>`/api/${path}?${new URLSearchParams(params)}`;
const thumb=id=>url('thumbnail',{slide:id});
const reviewThumb=id=>url('review-thumbnail',{slide:id,v:2});
const crop=r=>url('review-patch',{run:analysis.id,patch:r.patch_id});
async function api(path,options){const response=await fetch(path,options);const data=await response.json();if(!response.ok)throw new Error(data.error||`HTTP ${response.status}`);return data;}
function toast(message){const t=$('#toast');t.textContent=message;t.classList.add('show');clearTimeout(toastTimer);toastTimer=setTimeout(()=>t.classList.remove('show'),5000);}
function remember(review){if(!analysis)return;history[analysis.analysis_key]={analysis,review};try{localStorage.setItem(KEY,JSON.stringify(history));}catch{toast('Browser storage full or unavailable; export this review before leaving.');}}
function download(name,value){const b=new Blob([JSON.stringify(value,null,2)],{type:'application/json'}),u=URL.createObjectURL(b),a=document.createElement('a');a.href=u;a.download=name;a.click();setTimeout(()=>URL.revokeObjectURL(u),1000);}
function navigate(p){if(!(p in titles))return;page=p;location.hash=p;render();window.scrollTo({top:0,behavior:'instant'});}
function setAnalysis(value){analysis=value;selected=value.regions[0]?.patch_id||null;listPage=0;zoom=1;pan={x:0,y:0};tab='regions';loadMessage='';errorMessage='';render();}
function config(){return {slide:activeId,...settings};}
async function loadSaved(){const version=++requestVersion;analysis=null;selected=null;listPage=0;errorMessage='';if(!hasSaved()){loadMessage='';render();return;}loadMessage='Loading saved review queue…';render();try{const result=await api(url('saved',config()));if(version===requestVersion)setAnalysis(result);}catch(e){if(version===requestVersion){loadMessage='';errorMessage=e.message;render();}}}
async function runLive(){if(jobActive||!library.live_available)return;jobActive=true;const version=++requestVersion;const cfg=config();loadMessage='Submitting live GPU inference…';errorMessage='';render();try{const {job_id}=await api('/api/live',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(cfg)});for(;;){await new Promise(r=>setTimeout(r,1000));const state=await api(url('job',{id:job_id}));if(state.status==='error')throw new Error(state.message);if(state.status==='done'){if(version===requestVersion)setAnalysis(state.result);break;}if(version===requestVersion){loadMessage=state.message;const status=$('#analysis-status');if(status)status.textContent=loadMessage;}}}catch(e){if(version===requestVersion){loadMessage='';errorMessage=e.message;}}finally{jobActive=false;render();}}
function openCase(id){if(jobActive){toast('A live analysis is running. Finish it before changing slides.');return;}activeId=id;page='review';location.hash='review';loadSaved();}
function btn(text,action,name='',primary=false,extra=''){return `<button class="btn${primary?' primary':''}" data-action="${action}" ${extra}>${name?icon(name):''}${text}</button>`;}
function navButton(id,name,ico){return `<button data-nav="${id}" class="${page===id?'active':''}">${icon(ico)}<span>${name}</span>${id==='slides'?`<span class="count">${cases.length}</span>`:''}</button>`;}
function heading(title,subtitle,actions=''){return `<div class="page-heading"><div><h1>${title}</h1><p class="subtitle">${subtitle}</p></div><div class="heading-actions">${actions}</div></div>`;}
function stat(label,value,meta,name,action=''){return `<article class="panel stat"><div><div class="stat-label">${label}</div><div class="stat-value">${value}</div>${action||`<div class="stat-meta">${meta}</div>`}</div><span class="stat-icon">${icon(name)}</span></article>`;}
function render(){viewerObserver?.disconnect();nativeObserver?.disconnect();if(nativeFrame)cancelAnimationFrame(nativeFrame);nativeFrame=0;if(!library){$('#app').innerHTML=`<main><section class="panel empty-state"><h1>MetaSpot</h1><p>${esc(errorMessage||'Connecting to the local MetaSpot V2 service…')}</p>${errorMessage?'<button class="btn" onclick="location.reload()">Retry</button>':''}</section></main>`;return;}
 document.title=`MetaSpot · ${titles[page]}`;
 $('#app').innerHTML=`<aside class="sidebar" aria-label="Main navigation"><a class="brand" href="#overview" data-nav="overview"><img src="assets/mark.svg" alt=""><div><strong>MetaSpot</strong><small>SEE WHAT MATTERS</small></div></a><div class="nav-label">WORKSPACE</div><nav class="nav">${navButton('overview','Overview','grid')}${navButton('slides','Slide library','slides')}${navButton('review','Slide review','scan')}<div class="nav-divider"></div>${navButton('experiments','Experiments','chart')}${navButton('reports','Review reports','file')}${navButton('method','Project guide','book')}</nav><div class="sidebar-bottom"></div></aside><div class="shell"><header class="topbar"><button class="icon-btn bare mobile-menu" data-action="menu" aria-label="Toggle navigation">${icon('menu')}</button><div class="breadcrumb"><span>Workspace</span>${icon('chevron')}<span>${titles[page]}</span></div><div class="top-actions"><div class="searchbox">${icon('search')}<input id="global-search" aria-label="Search slides" placeholder="Search slides…"></div><button class="icon-btn theme-toggle" data-action="theme" aria-label="Toggle light/dark mode">${icon(document.documentElement.dataset.theme==='dark'?'sun':'moon')}</button><button class="icon-btn bare" data-nav="method" aria-label="Project guide">${icon('help')}</button></div></header><div class="demo-banner"><div>${icon('info')}<span><strong>MetaSpot V2 · ${library.live_available?'Live model available':'Saved results only — CUDA unavailable'}</strong><span> · 180 CAMELYON16 WSIs · formal results from 34 held-out slides</span></span></div><button class="text-btn" data-nav="method">Evaluation guide</button></div><main id="main" tabindex="-1">${({overview:overviewPage,slides:slidesPage,review:reviewPage,experiments:experimentsPage,reports:reportsPage,method:methodPage}[page])()}<footer class="page-footer"><span>${icon('shield')}Research use only · Not for clinical diagnosis</span><span>MetaSpot / EECS E6893 · V2</span></footer></main></div>`;
 bindViewer();
}
function overviewPage(){const p=experiments.primary.find(r=>r.strategy==='greedy'),t=experiments.runtime.find(r=>r.strategy==='greedy');return heading('Workspace overview','All study slides, actual review queues and frozen held-out experiment results.',btn('Open slide library','library','slides',true))+`<section class="panel welcome-panel"><div><span class="pill green">FROZEN V2 EXPERIMENT</span><h2>Find your focus.<br>Keep the whole picture.</h2><p>Inspect ranked fine-resolution windows, compare selection strategies, and run the trained models on the GPU host.</p>${btn('Continue slide review','review','scan',true)}</div><div class="welcome-visual"><img src="${thumb(activeId)}" alt="Actual CAMELYON16 slide"></div></section><div class="stats-grid">${stat('Study slides',cases.length,`${library.split_counts.test} held-out test WSIs`,'slides')}${stat('Small-lesion recall',pct(p.recall),'Greedy · C=50%, B=5%','scan')}${stat('Runtime saved',`${t.runtime_savings_pct.toFixed(2)}%`,'Three live benchmark repetitions','clock')}${stat('Fine patches saved',pct(t.fine_scan_savings,1),'Greedy vs exhaustive','layers')}</div><div class="section-heading"><h2>Slide library</h2><button class="text-btn" data-nav="slides">View all slides</button></div><section class="panel table-wrap">${caseTable(cases.slice(0,5))}</section><div class="callout" style="margin-top:18px">The 180-slide study used 120 training, 20 validation, 34 held-out test and 6 excluded legacy test slides. All 180 are available for live inference; saved queues are available where evaluation artifacts exist. Formal experiment results still use only the 34 held-out slides.</div>`;}
function caseTable(list){return `<table><thead><tr><th>Slide</th><th>Source</th><th>Fine candidates</th><th>Review status</th><th>Action</th></tr></thead><tbody>${list.length?list.map(c=>`<tr><td><div class="table-slide"><img loading="lazy" src="${thumb(c.id)}" alt="${esc(c.id)} thumbnail"><div><span class="table-title">${esc(c.name)}</span><span class="table-sub">${esc(c.id)} · ${esc(splitLabel(c.split))}</span></div></div></td><td>${esc(c.source)}<span class="table-sub">${c.saved_available?(library.live_available?'Saved + live':'Saved only'):(library.live_available?'Live only':'CUDA required')}</span></td><td>${num(c.fine_candidates)}</td><td><span class="pill ${statusFor(c)==='Review recorded'?'green':'outline'}">${statusFor(c)}</span></td><td><button class="btn small" data-case="${esc(c.id)}" ${jobActive?'disabled':''}>Review slide</button></td></tr>`).join(''):'<tr><td colspan="5">No matching slides.</td></tr>'}</tbody></table>`;}
function filtered(){return filterSlides(cases,splitFilter,query);}
function libraryRows(){const list=filtered();libraryPage=Math.min(libraryPage,Math.max(0,Math.ceil(list.length/PAGE_SIZE)-1));return list.slice(libraryPage*PAGE_SIZE,(libraryPage+1)*PAGE_SIZE);}
function libraryFooter(){const n=filtered().length;return `<span id="case-count">${n} matching slides · ${n?libraryPage*PAGE_SIZE+1:0}–${Math.min(n,(libraryPage+1)*PAGE_SIZE)} shown</span><div class="library-pager">${btn('Previous','library-prev','',false,libraryPage===0?'disabled':'')}<span>${n?libraryPage+1:0} / ${Math.ceil(n/PAGE_SIZE)}</span>${btn('Next','library-next','',false,(libraryPage+1)*PAGE_SIZE>=n?'disabled':'')}</div>`;}
function refreshLibrary(){const rows=libraryRows();$('#case-table').innerHTML=caseTable(rows);$('#library-footer').innerHTML=libraryFooter();}
function slidesPage(){const filters=['all','train','val','test','legacy_test'];const rows=libraryRows();return heading('Slide library','All 180 real CAMELYON16 WSIs. Filter by study split or search by slide ID.')+`<section class="panel"><div class="toolbar library-toolbar"><div class="searchbox">${icon('search')}<input id="case-search" placeholder="Search by slide name or ID…" value="${esc(query)}" aria-label="Filter slide library"></div><select id="split-filter" aria-label="Dataset split">${filters.map(k=>`<option value="${k}" ${k===splitFilter?'selected':''}>${esc(splitLabel(k))} (${k==='all'?cases.length:library.split_counts[k]})</option>`).join('')}</select><span class="pill green">${cases.length} indexed slides</span></div><div class="table-wrap" id="case-table">${caseTable(rows)}</div><div class="table-foot" id="library-footer">${libraryFooter()}</div></section><div class="callout" style="margin-top:18px">Training and validation slides are not independent test evidence. Legacy test slides are excluded from the V2 experiment. Only the 34 held-out test slides contribute to the Experiments page. Live results never modify those metrics.</div>`;}
function overlay(){if(!analysis||tab!=='regions')return '';return analysis.regions.map(r=>{const b=regionBounds(r,analysis.dimensions);return `<button class="region-box ${r.tumor_score>=.8?'high':''} ${r.patch_id===selected?'selected':''}" data-region="${esc(r.patch_id)}" style="left:${b.x}%;top:${b.y}%;width:${b.w}%;height:${b.h}%" aria-label="Review rank ${r.review_rank}">${r.patch_id===selected?`<span>#${r.review_rank} · ${r.tumor_score.toFixed(3)}</span>`:''}</button>`;}).join('');}
function queueCards(r){const start=listPage*20,regions=analysis.regions.slice(start,start+20);return regions.map(x=>`<button class="region-card ${selected===x.patch_id?'active':''}" data-region="${esc(x.patch_id)}"><div class="region-info"><strong>Rank ${x.review_rank}</strong><small>${esc(r.decisions[x.patch_id]?decisionName(r.decisions[x.patch_id]):reason(x.selection_reason))}</small></div><div><span class="region-score">${x.tumor_score.toFixed(4)}</span><span class="score-label">model score</span></div></button>`).join('');}
function reviewPage(){const s=slide(),a=analysis,r=current(),n=a?.regions.length||0,count=a?reviewedCount(r,a):0,region=selectedRegion(),busy=jobActive?'disabled':'';return heading('Slide review','Coarse-to-fine selection, ranked native-resolution windows, and human review.',btn('Analysis settings','settings','settings',false,busy)+btn('Run live model','live','activity',true,jobActive||!library.live_available?'disabled':'')+btn('Export review','export','download',false,a?'':'disabled'))+`<div class="panel case-strip"><div class="slide-icon">${icon('slides')}</div><div><div class="case-name">${esc(s.name)}</div><div class="case-details"><span>${s.id}</span><span>CAMELYON16 · ${esc(splitLabel(s.split))}</span></div></div><div class="case-state"><span class="pill ${a?.source==='live'?'green':'outline'}">${a?.source==='live'?'Live GPU result':a?'Saved V2 result':'No analysis loaded'}</span><button class="case-select" data-nav="slides">Change slide ${icon('down')}</button></div></div><div class="panel analysis-controls"><span><strong>${label(settings.strategy)}</strong> · C=${pct(settings.C,0)} · B=${pct(settings.B,0)}</span><div>${hasSaved()?btn('Load saved result','saved','file',false,busy):'<span class="helper">No saved queue · live inference required</span>'}</div><p id="analysis-status" role="status">${esc(loadMessage||'')}</p>${errorMessage?`<p class="error-text">${esc(errorMessage)}</p>`:''}</div>`+(a?`<div class="stats-grid">${stat('Fine patches scored',num(a.fine_scored),`${num(a.fine_candidates)} candidates`,'layers')}${stat('Review windows',num(n),`Actual B: ${pct(a.actual_B)}`,'scan')}${stat('Review progress',`${count}<small>/ ${n}</small>`,r.complete?'Review completed':'Regions assessed','circlecheck')}${stat('Analysis time',a.source==='live'?seconds(a.live_seconds):a.recorded_seconds!=null?seconds(a.recorded_seconds):'Not recorded',a.source==='live'?'Current live run · includes ranking':a.recorded_seconds!=null?esc(a.recorded_time_source)+' · saved result':'No per-slide timing for these settings','clock')}</div><div class="review-layout"><div><section class="panel viewer-panel" id="viewer-panel"><div class="panel-head"><div><h2>Slide explorer</h2><p>Higher-detail WSI overview · ${num(a.dimensions[0])} × ${num(a.dimensions[1])} level-0 pixels</p></div><button class="text-btn" data-action="reference">View reference ${icon('layers')}</button></div><div class="viewer-top"><div class="tabs"><button data-tab="regions" class="${tab==='regions'?'active':''}">Ranked regions</button><button data-tab="tissue" class="${tab==='tissue'?'active':''}">Tissue only</button></div><div class="viewer-actions">${['zoom-out','zoom-in','fit','fullscreen'].map((action,i)=>`<button class="icon-btn" data-action="${action}" aria-label="${action}">${icon(['minus','plus','scan','fit'][i])}</button>${i===0?`<input class="metaspot-zoom-slider" id="explorer-zoom-slider" type="range" min="100" max="400" step="5" value="${Math.round(zoom*100)}" aria-label="Slide explorer zoom"><span class="zoom-value" id="zoom-label">${Math.round(zoom*100)}%</span>`:''}`).join('')}</div></div><div class="viewport" id="viewport"><div class="image-stage" id="image-stage"><div class="image-wrap"><img class="slide-image" src="${reviewThumb(activeId)}" alt="Actual whole-slide overview" draggable="false">${overlay()}</div></div><div class="viewport-caption">${tab==='regions'?'ACTUAL RANKED REVIEW WINDOWS':'ORIGINAL TISSUE OVERVIEW'}</div><span class="pan-hint">Drag to pan · Zoom overview</span><div class="map" aria-hidden="true"><img src="${reviewThumb(activeId)}" alt=""><div class="map-frame" id="map-frame"></div></div></div><div class="viewer-footer"><span>Displayed windows respect the tissue-area budget.</span><span>Native crop below</span></div></section>${region?`<section class="panel native-panel"><div class="panel-head"><div><h2>Native fine-resolution window</h2><p>Rank ${region.review_rank} · model patch ${region.patch_size} × ${region.patch_size} pixels · downsample ${region.downsample.toFixed(2)}×</p></div><span class="pill green">${region.tumor_score.toFixed(6)}</span></div><div class="native-body inline-native-body"><div class="inline-native-tools"><button type="button" class="btn" id="inline-native-minus" aria-label="Zoom out native tissue">−</button><input class="metaspot-zoom-slider" id="inline-native-slider" type="range" min="0" max="100" step="1" value="0" aria-label="Native tissue zoom"><output id="inline-native-zoom">100%</output><button type="button" class="btn" id="inline-native-plus" aria-label="Zoom in native tissue">+</button><button type="button" class="btn" id="inline-native-fit">Fit view</button><button type="button" class="btn" id="inline-native-one">1:1 pixels</button></div><div class="inline-native-stage" id="inline-native-stage" tabindex="0" aria-label="Native tissue context. Scroll to zoom, drag or use arrow keys to pan."><img id="review-detail-image" src="${url('review-context',{run:a.id,patch:region.patch_id})}" alt="Original WSI tissue surrounding rank ${region.review_rank}; teal box marks the scored patch" draggable="false" hidden><div id="inline-native-status" role="status">Loading native tissue context…</div></div><div class="inline-native-meta"><p id="review-detail-resolution">Loading native crop…</p><p><strong>Level-0 position:</strong> X ${num(region.x)} · Y ${num(region.y)} · ${esc(reason(region.selection_reason))}</p><p>Cumulative formal review area: ${pct(region.cumulative_review_fraction,3)}</p><p class="helper"><span class="native-box-legend"></span> Teal outline = scored model patch. Surrounding tissue is inspection context outside the formal review budget. Scroll to zoom · Drag to pan · 1:1 = source pixels at display size.</p></div></div></section>`:''}<p class="viewer-note">${icon('info')}Model softmax scores are not calibrated probabilities. The reference mask is separate and never used for model ranking.</p></div><section class="panel regions-panel"><div class="panel-head"><div><h2>Priority regions</h2><p>Fine score descending · all windows within B</p></div><span class="pill outline">${num(n)}</span></div><div class="progress-wrap"><div class="progress-label"><span>Review progress</span><strong>${count} of ${n}</strong></div><div class="progress-track"><i style="width:${n?count/n*100:0}%"></i></div></div><div class="region-list">${n?queueCards(r):'<p class="helper">No complete review window fits this budget.</p>'}</div><div class="queue-pager">${btn('Previous','prev','',false,listPage===0?'disabled':'')}<span>${n?listPage+1:0} / ${Math.ceil(n/20)}</span>${btn('Next','next','',false,(listPage+1)*20>=n?'disabled':'')}</div>${region?`<div class="region-detail"><div class="detail-label"><span>Rank ${region.review_rank}</span><span class="pill green">${esc(reason(region.selection_reason))}</span></div><p>Review the native fine-resolution window and record your assessment.</p><div class="decision-label">Your assessment</div><div class="decision-buttons">${[['flagged','Flag','flag'],['dismissed','Dismiss','close'],['uncertain','Unsure','help']].map(([value,text,i])=>`<button data-decision="${value}" class="${r.decisions[selected]===value?'chosen':''}">${icon(i)}${text}</button>`).join('')}</div><div class="region-status">${esc(decisionName(r.decisions[selected]))}</div></div>`:''}<div class="region-detail">${btn(r.complete?'Review complete':'Complete review','complete','check',true,r.complete?'disabled':'')}</div></section></div><section class="panel notes-panel"><div class="notes-main"><label for="review-notes">Reviewer notes</label><textarea id="review-notes" maxlength="3000" placeholder="Record observations or questions…">${esc(r.notes)}</textarea><div class="notes-meta"><span>Browser-local review</span><span id="note-count">${r.notes.length} / 3,000</span></div></div><div class="session-info"><strong>Analysis context</strong><dl><dt>Selection</dt><dd>${label(a.strategy)}</dd><dt>Exploration</dt><dd>${pct(a.exploration,0)}</dd><dt>Seed</dt><dd>${a.seed}</dd><dt>Fine model</dt><dd>V2 frozen checkpoint</dd><dt>Source</dt><dd>${a.source==='live'?'Live model':'Saved experiment'}</dd><dt>Dataset split</dt><dd>${esc(splitLabel(a.split||s.split))}</dd></dl></div></section>${a.evaluation?`<details class="panel evaluation-detail"><summary>Saved ground-truth evaluation (research only)</summary><p>${a.evaluation.detected_components} / ${a.evaluation.total_components} raster components detected · ${a.evaluation.negative_review_windows} negative review windows. Not official FROC.</p></details>`:''}`:`<section class="panel empty-state">${icon('scan')}<h2>${loadMessage?'Loading analysis':'No review queue loaded'}</h2><p>${esc(loadMessage||(hasSaved()?'Load the saved result or run the live model for this slide.':library.live_available?'No saved review queue. Choose settings and click Run live model.':'No saved queue and CUDA is unavailable.'))}</p><img class="unscored-thumb" src="${thumb(activeId)}" alt="Actual WSI overview before analysis"><p class="helper">Original WSI thumbnail only; no model predictions shown.</p></section>`);}
function experimentsPage(){const rows=experiments.primary;return heading('Experiments','Measured performance on the 34 held-out slides. No invented values.',btn('Export experiment data','export-experiments','download'))+`<div class="chart-grid"><section class="panel"><div class="panel-head"><div><h2>Small-lesion recall</h2><p>C=50% guided/random; exhaustive C=100% · B=5%</p></div><span class="pill green">Frozen test</span></div><div class="chart-body">${rows.map(e=>`<div class="chart-row"><span>${label(e.strategy)}</span><div class="bar-track"><div class="bar-fill" style="width:${e.recall*100}%"></div></div><strong>${pct(e.recall,1)}</strong></div>`).join('')}</div><p class="chart-note">Image-derived lesion components ≤2 mm; paired slide-level bootstrap.</p></section><section class="panel comparison-info"><span class="pill green">RESEARCH QUESTION</span><h3>How much can we see with less processing?</h3><p>Compare at identical tissue-review area B. Runtime is measured separately on live inference; Random was not timed.</p><p>Absolute recall has wide confidence intervals. The paired differences are exploratory, not a clinical noninferiority test.</p></section></div><section class="panel"><div class="panel-head"><h2>Primary operating-point comparison</h2><span class="pill outline">34 slides</span></div><div class="table-wrap"><table><thead><tr><th>Strategy</th><th>C / B</th><th>Detected / total</th><th>Recall (95% CI)</th><th>Negative windows / slide</th><th>Mean live runtime</th><th>Speedup</th></tr></thead><tbody>${rows.map(e=>`<tr><td>${label(e.strategy)}</td><td>${pct(e.C,0)} / ${pct(e.B,0)}</td><td>${e.detected_components} / ${e.total_components}</td><td>${pct(e.recall)} (${pct(e.ci95_low,1)}–${pct(e.ci95_high,1)})</td><td>${e.false_windows_per_slide.toFixed(2)}</td><td>${seconds(e.runtime_s)}${e.runtime_sd_s==null?'':` ± ${e.runtime_sd_s.toFixed(2)} SD`}</td><td>${e.speedup==null?'Not timed':e.speedup.toFixed(2)+'×'}</td></tr>`).join('')}</tbody></table></div></section><div class="section-heading"><h2>Measured results and uncertainty</h2></div><div class="figures-grid">${experiments.figures.map(f=>`<section class="panel figure-card"><img loading="lazy" src="${url('figure',{name:f})}" alt="${esc(f.replaceAll('_',' '))}"></section>`).join('')}</div><p class="viewer-note">Benchmark includes model setup, WSI reads, model inference and selection; excludes preprocessing, ranking, metrics and export. Runtime and patch counts are different measures.</p>`;}
function reportsPage(){const items=Object.entries(history).filter(([,x])=>x.analysis&&x.review);return heading('Review reports','Export actual model output, provenance and your browser-local assessments.')+`<div class="report-grid">${items.map(([key,x])=>`<article class="panel report-card"><div class="report-top"><span class="stat-icon">${icon('file')}</span><span class="pill ${x.review.complete?'green':'amber'}">${x.review.complete?'Completed':'Draft'}</span></div><h2>${esc(x.analysis.slide_id)}</h2><p>${label(x.analysis.strategy)} · C=${pct(x.analysis.C,0)}, B=${pct(x.analysis.B,0)} · ${x.analysis.source==='live'?'Live':'Saved'}</p><div class="metadata-list"><span>Assessed windows</span><b>${reviewedCount(x.review,x.analysis)} / ${x.analysis.regions.length}</b><span>Notes</span><b>${esc(x.review.notes||'None recorded')}</b></div><button class="btn small" data-export-key="${esc(key)}">${icon('download')}Export JSON</button></article>`).join('')}<article class="panel report-card"><div class="report-top"><span class="stat-icon">${icon('chart')}</span><span class="pill green">Actual V2 experiment</span></div><h2>Strategy comparison</h2><p>Frozen held-out results, paired bootstrap, patch metrics and three-repetition runtime benchmark.</p>${btn('Export results','export-experiments','download')}</article></div>${items.length?'':'<p class="viewer-note">No assessments saved in this browser yet. Open a slide and record a decision or note.</p>'}`;}
function methodPage(){return heading('Project guide','Real model inference and reproducible retrospective review.')+`<div class="method-grid"><section class="panel method-card"><h2>Coarse to fine</h2><p>Greedy ranks fine candidates by mapped coarse scores; Hybrid reserves 20% for uniform exploration. Random selects without coarse inference; Exhaustive scores every fine candidate.</p><div class="method-flow"><span>WSI</span><span>Coarse screening</span><span>Budget selection</span><span>Fine model</span><span>Ranked review</span></div><p>C limits fine patches scored. B limits the union of masked tissue in displayed windows. Ranking stops before the first window exceeding B.</p></section><section class="panel method-card"><h2>Two distinct analysis sources</h2><p>Saved results replay existing validation or held-out test artifacts. Training and legacy slides without saved queues use live inference only. Run live model executes the local V2 trained checkpoints on the selected WSI and reads only selected fine patches. Live time is single-slide, includes ranking and uses one data-loader process; it is not the three-run benchmark.</p><p style="margin-top:12px">GPU: ${esc(library.gpu||'CUDA unavailable')}</p></section><section class="panel method-card"><h2>Images and reference</h2><p>Thumbnails and selected native-resolution crops are read from actual CAMELYON16 TIFFs. The reference overlay is generated from the stored raster tumor mask, separate from predictions. No arbitrary file uploads or new-slide preprocessing are enabled.</p></section><section class="panel method-card"><h2>Research limitations</h2><p>Internal held-out split of the labeled CAMELYON16 training cohort, not official challenge test; patient independence unverified. Raster components and negative review windows are proxy metrics, not official FROC. Browser-local review decisions are not diagnostic reports.</p><p style="margin-top:12px">Frozen experiment fingerprint: <code style="overflow-wrap:anywhere">${esc(library.frozen_sha256)}</code></p></section></div>`;}
function modal(title,body,footer='',wide=false){const d=$('#dialog');d.className=wide?'wide':'';d.innerHTML=`<div class="dialog-head"><h2 id="dialog-title">${title}</h2><button class="icon-btn bare" data-action="close" aria-label="Close dialog">${icon('close')}</button></div><div class="dialog-body">${body}</div>${footer?`<div class="dialog-footer">${footer}</div>`:''}`;if(!d.open)d.showModal();}
function showSettings(){modal('Analysis settings',`<p>Controls change the actual saved review queue or the next live inference run. Seed 42 and Hybrid exploration 20% are fixed.</p><label for="strategy">Selection strategy</label><select class="form-control" id="strategy">${['greedy','hybrid','random','exhaustive'].map(s=>`<option value="${s}" ${s===settings.strategy?'selected':''}>${label(s)}</option>`).join('')}</select><label for="compute">Fine compute budget C</label><select class="form-control" id="compute">${library.compute_budgets.concat([1]).map(c=>`<option value="${c}" ${c===settings.C?'selected':''}>${pct(c,0)}</option>`).join('')}</select><label for="budget">Tissue-review budget B</label><select class="form-control" id="budget">${library.review_budgets.map(b=>`<option value="${b}" ${b===settings.B?'selected':''}>${pct(b,0)}</option>`).join('')}</select><p class="helper" style="margin-top:12px">The frozen primary result is Greedy C=50%, B=5%. Other settings are descriptive, not test-set tuning.</p>`,btn('Cancel','close')+btn(hasSaved()?'Load saved result':'Apply settings','apply','check',true));syncSettings();}
function syncSettings(){const exhaustive=$('#strategy').value==='exhaustive',c=$('#compute');c.disabled=exhaustive;c.querySelector('option[value="1"]').disabled=!exhaustive;if(exhaustive)c.value='1';else if(c.value==='1')c.value='0.5';if(!c.value)c.value='0.5';}
function selectRegion(id){if(!analysis)return;const i=analysis.regions.findIndex(r=>r.patch_id===id);if(i<0)return;selected=id;listPage=Math.floor(i/20);render();}
// MetaSpot reference viewport zoom v1
// Each viewport fetch is an actual WSI crop in level-zero coordinates.
async function showReference(){
 const slideId=activeId;
 modal('Reference annotation — evaluation only',`<div id="reference-content" role="region" aria-label="Reference annotation viewer"><p role="status">Loading the stored reference annotation…</p></div>`,btn('Close','close'),true);
 const dialog=$('#dialog'),content=$('#reference-content');
 dialog.classList.add('reference-dialog');
 try{
  const data=await api(url('reference-info',{slide:slideId}));
  if(!dialog.open||!content.isConnected)return;
  const n=data.component_count;
  content.innerHTML=`<p class="ref-intro">Dataset reference annotation for <strong>${esc(slideId)}</strong>. This is not a model prediction and is never used to rank review windows.</p><div class="ref-controls"><div class="ref-field"><label for="ref-view">View</label><select id="ref-view" class="form-control">${data.views.map(v=>`<option value="${esc(v.id)}" ${v.id===data.default_view?'selected':''}>${esc(v.label)}</option>`).join('')}</select></div><label class="ref-toggle"><input type="checkbox" id="ref-mask" ${n?'checked':'disabled'}>Show annotation</label></div>${n?`<div class="ref-legend" id="ref-legend"><span><i class="ref-swatch"></i>Annotated tumor mask</span><span><i class="ref-ring"></i>Locator for tiny components (not their size)</span></div><p class="ref-summary">${num(n)} annotated raster component${n===1?'':'s'} · select Whole slide, all components, or an individual component.</p>`:'<div class="ref-empty">No annotated tumor pixels in the stored reference mask. This is not a model decision.</div>'}<div class="ref-zoom-toolbar"><div class="ref-zoom-buttons"><button class="btn" id="ref-minus" type="button" aria-label="Zoom out">−</button><input class="metaspot-zoom-slider" id="ref-zoom-slider" type="range" min="0" max="100" step="1" value="0" aria-label="Reference image zoom"><output id="ref-zoom-label" aria-live="off">100%</output><button class="btn" id="ref-plus" type="button" aria-label="Zoom in">+</button><button class="btn" id="ref-fit" type="button">Fit view</button><button class="btn" id="ref-native" type="button" title="One level-0 pixel per CSS pixel">1:1 pixels</button></div><span class="ref-res" id="ref-res"></span></div><div class="ref-stage ref-viewport" tabindex="0" role="group" aria-label="Zoomable reference image. Scroll to zoom, drag or use arrow keys to pan. Plus and minus keys zoom; Home fits the selected view."><img id="ref-image" alt="Reference WSI view" draggable="false" hidden><div id="ref-status" role="status">Loading reference image…</div></div><p class="ref-gesture-hint">Scroll or use +/− to zoom · Drag or use arrow keys to pan · Double-click to zoom toward a point.</p><p class="ref-footnote">Zoom requests new crops from the original WSI pyramid. The reference mask is stored at ${Number(data.mask_downsample).toFixed(1)}× downsample; zooming does not improve annotation resolution. The percentage is relative to Fit view, not microscope magnification.</p>`;
  const get=id=>content.querySelector('#'+id);
  const select=get('ref-view'),toggle=get('ref-mask'),img=get('ref-image'),status=get('ref-status'),legend=get('ref-legend');
  const stage=content.querySelector('.ref-viewport'),minus=get('ref-minus'),plus=get('ref-plus'),fit=get('ref-fit'),native=get('ref-native');
  const [W,H]=data.dimensions.map(Number);
  if(!Number.isFinite(W)||!Number.isFinite(H)||W<=0||H<=0)throw new Error('Invalid WSI dimensions');
  let vw=0,vh=0,fitScale=1,scale=1,cx=W/2,cy=H/2,initialized=false,dead=false;
  let timer=null,controller=null,serial=0,frame=null,objectURL=null,drag=null,observer=null;
  const alive=()=>!dead&&dialog.open&&content.isConnected;
  const clamp=(v,lo,hi)=>Math.max(lo,Math.min(hi,v));
  const selectedView=()=>data.views.find(v=>v.id===select.value)||data.views[0];
  const minScale=()=>Math.min(1,fitScale);
  const almost=(a,b)=>Math.abs(a-b)<=1e-6*Math.max(1,Math.abs(a),Math.abs(b));
  function say(message=''){
   status.hidden=!message;
   if(status.textContent!==message)status.textContent=message;
  }
  function clampCenter(){
   const hw=vw*scale/2,hh=vh*scale/2;
   cx=2*hw>=W?W/2:clamp(cx,hw,W-hw);
   cy=2*hh>=H?H/2:clamp(cy,hh,H-hh);
  }
  function visibleBounds(){
   return [Math.max(0,Math.floor(cx-vw*scale/2)),Math.max(0,Math.floor(cy-vh*scale/2)),Math.min(W,Math.ceil(cx+vw*scale/2)),Math.min(H,Math.ceil(cy+vh*scale/2))];
  }
  function paint(){
   clampCenter();
   get('ref-zoom-label').textContent=`${Math.round(100*fitScale/scale).toLocaleString('en-US')}%`;
   const slider=get('ref-zoom-slider'),range=Math.log(fitScale/minScale());
   slider.disabled=range<=1e-9;slider.value=String(range>1e-9?Math.round(100*Math.log(fitScale/scale)/range):0);slider.setAttribute('aria-valuetext',`${Math.round(100*fitScale/scale)}% of fit`);
   get('ref-res').textContent=scale<=1.000001?'Native-size view':`${scale.toFixed(scale>=10?0:1)} level-0 px / display px`;
   minus.disabled=almost(scale,fitScale);plus.disabled=almost(scale,minScale());native.disabled=plus.disabled;
   if(!frame){img.hidden=true;return;}
   const [x0,y0,x1,y1]=frame.bounds;
   img.style.left=`${vw/2+(x0-cx)/scale}px`;
   img.style.top=`${vh/2+(y0-cy)/scale}px`;
   img.style.width=`${(x1-x0)/scale}px`;
   img.style.height=`${(y1-y0)/scale}px`;
   img.hidden=false;
  }
  function cancel(){
   clearTimeout(timer);timer=null;serial++;
   if(controller){controller.abort();controller=null;}
  }
  function clearFrame(){
   frame=null;img.hidden=true;img.removeAttribute('src');
   if(objectURL){URL.revokeObjectURL(objectURL);objectURL=null;}
  }
  async function loadViewport(token){
   if(!alive()||token!==serial||!vw||!vh)return;
   const bounds=visibleBounds(),view=select.value,mask=toggle.checked?'1':'0';
   if(frame&&frame.key===`${view}|${mask}|${bounds.join(',')}`){say();return;}
   const abort=new AbortController();controller=abort;
   let pendingURL=null;
   say(frame?'Refreshing WSI detail…':'Loading WSI view…');
   try{
    const response=await fetch(url('reference',{slide:slideId,view,mask,bounds:bounds.join(',')}),{signal:abort.signal});
    if(!response.ok){let detail='';try{detail=(await response.json()).error||'';}catch{}throw new Error(detail||`HTTP ${response.status}`);}
    if(!response.headers.get('content-type')?.startsWith('image/'))throw new Error('Unexpected image response');
    const blob=await response.blob();
    if(!alive()||token!==serial)return;
    pendingURL=URL.createObjectURL(blob);
    const loaded=new Image();loaded.src=pendingURL;
    await loaded.decode();
    if(!alive()||token!==serial)return;
    const old=objectURL;objectURL=pendingURL;pendingURL=null;
    frame={bounds,key:`${view}|${mask}|${bounds.join(',')}`};
    img.alt=`${slideId} · ${selectedView().label}${mask==='1'?' · reference overlay':' · original tissue'}`;
    img.src=objectURL;paint();say();
    if(old)URL.revokeObjectURL(old);
   }catch(e){
    if(alive()&&token===serial&&e.name!=='AbortError')say(`Unable to refresh WSI view. ${frame?'Previous crop shown. ':''}${e.message}. Try Fit view or zoom again.`);
   }finally{
    if(pendingURL)URL.revokeObjectURL(pendingURL);
    if(controller===abort)controller=null;
   }
  }
  function schedule(delay=160){
   cancel();
   if(!alive()||!initialized)return;
   const token=serial;
   say(frame?'Refreshing WSI detail…':'Loading WSI view…');
   timer=setTimeout(()=>loadViewport(token),delay);
  }
  function layout(reset=false){
   if(!alive())return;
   const w=stage.clientWidth,h=stage.clientHeight;
   if(w<2||h<2)return;
   if(!reset&&initialized&&w===vw&&h===vh)return;
   const oldFit=fitScale,wasFit=almost(scale,oldFit);
   vw=w;vh=h;
   const [x0,y0,x1,y1]=selectedView().bounds;
   fitScale=Math.max((x1-x0)/vw,(y1-y0)/vh);
   if(reset||!initialized){cx=(x0+x1)/2;cy=(y0+y1)/2;scale=fitScale;}
   else scale=wasFit?fitScale:clamp(scale,minScale(),fitScale);
   initialized=true;paint();schedule(reset?0:120);
  }
  function zoomTo(target,point){
   if(!initialized)return;
   const next=clamp(target,minScale(),fitScale);
   if(almost(scale,next))return;
   const px=point?.x??vw/2,py=point?.y??vh/2;
   cx+=(px-vw/2)*(scale-next);cy+=(py-vh/2)*(scale-next);
   scale=next;paint();schedule();
  }
  function zoomBy(factor,point){zoomTo(scale/factor,point);}
  function pointAt(e){const b=stage.getBoundingClientRect();return{x:e.clientX-b.left,y:e.clientY-b.top};}
  function panBy(dx,dy){cx+=dx*scale;cy+=dy*scale;paint();schedule();}
  function stopDrag(e){
   if(!drag||e.pointerId!==drag.id)return;
   const moved=drag.moved;drag=null;stage.classList.remove('ref-dragging');
   if(moved)schedule(0);
  }
  function cleanup(){
   if(dead)return;dead=true;cancel();observer?.disconnect();clearFrame();
  }
  minus.addEventListener('click',()=>zoomBy(1/1.5));
  plus.addEventListener('click',()=>zoomBy(1.5));
  fit.addEventListener('click',()=>layout(true));
  native.addEventListener('click',()=>zoomTo(minScale()));
  get('ref-zoom-slider').addEventListener('input',e=>zoomTo(fitScale/Math.pow(fitScale/minScale(),Number(e.target.value)/100)));
  select.addEventListener('change',()=>{cancel();clearFrame();say('Loading selected view…');layout(true);});
  toggle.addEventListener('change',()=>{if(legend)legend.hidden=!toggle.checked;cancel();clearFrame();say('Loading reference image…');schedule(0);});
  stage.addEventListener('wheel',e=>{if(!initialized)return;e.preventDefault();const delta=e.deltaY*(e.deltaMode===1?16:e.deltaMode===2?vh:1);zoomBy(Math.exp(clamp(-delta*.002,-.7,.7)),pointAt(e));},{passive:false});
  stage.addEventListener('dblclick',e=>{e.preventDefault();zoomBy(2,pointAt(e));});
  stage.addEventListener('pointerdown',e=>{
   if(!initialized||drag||e.button!==0)return;
   stage.focus({preventScroll:true});
   drag={id:e.pointerId,x:e.clientX,y:e.clientY,cx,cy,moved:false};
   stage.setPointerCapture(e.pointerId);stage.classList.add('ref-dragging');
  });
  stage.addEventListener('pointermove',e=>{
   if(!drag||e.pointerId!==drag.id)return;
   const dx=e.clientX-drag.x,dy=e.clientY-drag.y;
   if(!drag.moved&&Math.hypot(dx,dy)<3)return;
   drag.moved=true;cancel();cx=drag.cx-dx*scale;cy=drag.cy-dy*scale;paint();say('Panning…');
  });
  stage.addEventListener('pointerup',stopDrag);
  stage.addEventListener('pointercancel',stopDrag);
  stage.addEventListener('lostpointercapture',stopDrag);
  stage.addEventListener('keydown',e=>{
   if(e.target!==stage||!initialized)return;
   const k=e.key,step=64;
   if(!['ArrowLeft','ArrowRight','ArrowUp','ArrowDown','+','=','-','_','Home'].includes(k))return;
   e.preventDefault();
   if(k==='ArrowLeft')panBy(-step,0);else if(k==='ArrowRight')panBy(step,0);else if(k==='ArrowUp')panBy(0,-step);else if(k==='ArrowDown')panBy(0,step);else if(k==='Home')layout(true);else zoomBy(k==='+'||k==='='?1.5:1/1.5);
  });
  dialog.addEventListener('close',cleanup,{once:true});
  observer=new ResizeObserver(()=>{if(!alive()){cleanup();return;}layout();});
  observer.observe(stage);
  layout(true);
 }catch(e){if(dialog.open&&content.isConnected)content.innerHTML=`<p class="error-text">${esc(e.message)}</p>`;}
}

const actions={'library-prev':()=>{libraryPage=Math.max(0,libraryPage-1);refreshLibrary();},'library-next':()=>{libraryPage++;refreshLibrary();},library:()=>navigate('slides'),review:()=>navigate('review'),saved:()=>!jobActive&&loadSaved(),live:()=>runLive(),settings:()=>!jobActive&&showSettings(),close:()=>$('#dialog').close(),apply:()=>{settings={strategy:$('#strategy').value,C:Number($('#compute').value),B:Number($('#budget').value)};$('#dialog').close();loadSaved();},reference:()=>showReference(),export:()=>analysis&&download(`MetaSpot-${analysis.slide_id}-${analysis.source}-review.json`,exportReview(analysis,current())),'export-experiments':()=>download('MetaSpot-v2-frozen-test-results.json',experiments),complete:()=>{if(!analysis||!canComplete(analysis,current())){toast('Assess every ranked review window before completing the review.');return;}remember({...current(),complete:true,updatedAt:new Date().toISOString()});render();toast('Review saved.');},prev:()=>{listPage=Math.max(0,listPage-1);render();},next:()=>{listPage=Math.min(Math.ceil(analysis.regions.length/20)-1,listPage+1);render();},theme:()=>{const t=document.documentElement.dataset.theme==='dark'?'light':'dark';document.documentElement.dataset.theme=t;try{localStorage.setItem('metaspot-theme',t);}catch{}render();},menu:()=>$('.sidebar')?.classList.toggle('open'),'zoom-in':()=>adjustZoom(.25),'zoom-out':()=>adjustZoom(-.25),fit:()=>{zoom=1;pan={x:0,y:0};updateTransform();},fullscreen:async()=>{try{if(document.fullscreenElement)await document.exitFullscreen();else await $('#viewer-panel').requestFullscreen();}catch{toast('Fullscreen unavailable.');}}};
document.addEventListener('click',e=>{const el=e.target.closest('[data-nav],[data-case],[data-region],[data-decision],[data-tab],[data-action],[data-export-key]');if(!el)return;if(el.dataset.nav){e.preventDefault();navigate(el.dataset.nav);}else if(el.dataset.case)openCase(el.dataset.case);else if(el.dataset.region)selectRegion(el.dataset.region);else if(el.dataset.decision&&analysis&&selected){remember(setDecision(current(),selected,el.dataset.decision,analysis));render();}else if(el.dataset.tab){tab=el.dataset.tab;render();}else if(el.dataset.exportKey){const x=history[el.dataset.exportKey];if(x)download(`MetaSpot-${x.analysis.slide_id}-review.json`,exportReview(x.analysis,x.review));}else if(el.dataset.action)actions[el.dataset.action]?.();});
document.addEventListener('input',e=>{if(e.target.id==='review-notes'&&analysis){remember({...current(),notes:e.target.value,updatedAt:new Date().toISOString()});$('#note-count').textContent=`${e.target.value.length} / 3,000`;}else if(e.target.id==='case-search'){query=e.target.value;libraryPage=0;refreshLibrary();}});
document.addEventListener('change',e=>{if(e.target.id==='strategy')syncSettings();else if(e.target.id==='split-filter'){splitFilter=e.target.value;libraryPage=0;refreshLibrary();}});
document.addEventListener('keydown',e=>{if(e.key==='Enter'&&e.target.id==='global-search'){query=e.target.value;splitFilter='all';libraryPage=0;navigate('slides');$('#case-search')?.focus();}});
window.addEventListener('hashchange',()=>{const target=location.hash.slice(1);if(target in titles&&target!==page){page=target;render();}});
// MetaSpot slide review sharpness v2
// Resize the actual image box at each zoom level instead of scaling a
// low-resolution compositor layer. During pan, translate only, with no I/O.
let reviewPaint=null,reviewFrame=0;
function adjustZoom(delta){
 const next=Math.min(4,Math.max(1,zoom+delta));
 if(next!==zoom){const factor=next/zoom;pan={x:pan.x*factor,y:pan.y*factor};zoom=next;}
 if(zoom===1)pan={x:0,y:0};
 updateTransform();
}
function updateTransform(){
 if(reviewPaint&&!reviewFrame){reviewFrame=requestAnimationFrame(()=>{reviewFrame=0;reviewPaint?.();});}
}
function bindViewer(){
 if(reviewFrame)cancelAnimationFrame(reviewFrame);
 reviewFrame=0;reviewPaint=null;
 const v=$('#viewport'),stage=$('#image-stage');
 if(!v||!stage||!analysis)return;
 const wrap=stage.querySelector('.image-wrap'),map=$('#map-frame'),label=$('#zoom-label');
 const [w,h]=analysis.dimensions,ratio=w/h;
 let vw=0,vh=0,fit=0,fitH=0,drag=null,lastW=0,lastH=0;
 function measure(){
  vw=v.clientWidth;vh=v.clientHeight;
  if(!vw||!vh)return;
  fit=Math.min(vw,vh*ratio);fitH=fit/ratio;
  updateTransform();
 }
 reviewPaint=()=>{
  if(!stage.isConnected||!fit||!fitH)return;
  const sw=fit*zoom,sh=fitH*zoom;
  // Only change layout when zoom/viewport changes, not during dragging.
  if(lastW!==sw||lastH!==sh){
   wrap.style.width=`${sw}px`;wrap.style.height=`${sh}px`;
   lastW=sw;lastH=sh;
   if(label)label.textContent=`${Math.round(zoom*100)}%`;const slider=$('#explorer-zoom-slider');if(slider){slider.value=String(Math.round(zoom*100));slider.setAttribute('aria-valuetext',`${Math.round(zoom*100)}% of fit`);}
   if(map){map.style.width=`${Math.min(100,100*vw/sw)}%`;map.style.height=`${Math.min(100,100*vh/sh)}%`;map.style.right='auto';map.style.bottom='auto';}
  }
  const maxX=Math.max(0,(sw-vw)/2),maxY=Math.max(0,(sh-vh)/2);
  pan.x=Math.max(-maxX,Math.min(maxX,pan.x));pan.y=Math.max(-maxY,Math.min(maxY,pan.y));
  stage.style.transform=drag?`translate3d(${pan.x}px,${pan.y}px,0)`:(pan.x||pan.y?`translate(${pan.x}px,${pan.y}px)`:'none');
  if(map){
   map.style.left=`${Math.max(0,50-50*vw/sw-100*pan.x/sw)}%`;
   map.style.top=`${Math.max(0,50-50*vh/sh-100*pan.y/sh)}%`;
  }
 };
 measure();viewerObserver=new ResizeObserver(()=>{lastW=lastH=0;measure();});viewerObserver.observe(v);
 $('#explorer-zoom-slider')?.addEventListener('input',e=>adjustZoom(Number(e.target.value)/100-zoom));
 v.addEventListener('pointerdown',e=>{
  if(e.button!==0||drag||e.target.closest('button'))return;
  drag={id:e.pointerId,x:e.clientX,y:e.clientY,px:pan.x,py:pan.y};
  v.setPointerCapture(e.pointerId);v.classList.add('dragging');
 });
 v.addEventListener('pointermove',e=>{
  if(!drag||e.pointerId!==drag.id)return;
  pan={x:drag.px+e.clientX-drag.x,y:drag.py+e.clientY-drag.y};updateTransform();
 });
 const release=e=>{if(drag&&e.pointerId===drag.id){drag=null;v.classList.remove('dragging');updateTransform();}};
 v.addEventListener('pointerup',release);v.addEventListener('pointercancel',release);v.addEventListener('lostpointercapture',release);
 bindInlineNative();
}

// MetaSpot inline review v3
let nativeObserver=null,nativeFrame=0;
function bindInlineNative(){
 nativeObserver?.disconnect();nativeObserver=null;
 if(nativeFrame)cancelAnimationFrame(nativeFrame);nativeFrame=0;
 const stage=$('#inline-native-stage'),img=$('#review-detail-image');
 if(!stage||!img)return;
 const status=$('#inline-native-status'),info=$('#review-detail-resolution'),slider=$('#inline-native-slider'),out=$('#inline-native-zoom');
 const minus=$('#inline-native-minus'),plus=$('#inline-native-plus'),fitButton=$('#inline-native-fit'),one=$('#inline-native-one');
 const buttons=[minus,plus,fitButton,one];
 let loaded=false,fit=1,z=1,px=0,py=0,w=0,h=0,drag=null,lastW=0,lastH=0;
 const clamp=(x,lo,hi)=>Math.max(lo,Math.min(hi,x));
 const maxZoom=()=>Math.max(8,1/fit);
 function setEnabled(on){slider.disabled=!on;buttons.forEach(b=>b.disabled=!on);}
 function draw(){
  if(!loaded||!stage.isConnected||!w||!h)return;
  const iw=img.naturalWidth*fit*z,ih=img.naturalHeight*fit*z;
  px=clamp(px,-Math.max(0,(iw-w)/2),Math.max(0,(iw-w)/2));
  py=clamp(py,-Math.max(0,(ih-h)/2),Math.max(0,(ih-h)/2));
  if(iw!==lastW||ih!==lastH){
   img.style.width=`${iw}px`;img.style.height=`${ih}px`;lastW=iw;lastH=ih;
  }
  img.style.transform=`translate(-50%,-50%) translate(${px}px,${py}px)`;
  const percent=Math.round(z*100);
  out.textContent=`${percent}%`;slider.value=String(Math.round(100*Math.log(z)/Math.log(maxZoom())));
  slider.setAttribute('aria-valuetext',`${percent}% of fit`);
  minus.disabled=z<=1.000001;plus.disabled=z>=maxZoom()-.000001;
 }
 function paint(){if(!nativeFrame)nativeFrame=requestAnimationFrame(()=>{nativeFrame=0;draw();});}
 function measure(){
  if(!loaded||!stage.isConnected)return;
  const nw=stage.clientWidth,nh=stage.clientHeight;if(!nw||!nh)return;
  w=nw;h=nh;const old=fit;fit=Math.min(w/img.naturalWidth,h/img.naturalHeight);
  if(old>0){px*=fit/old;py*=fit/old;}z=clamp(z,1,maxZoom());paint();
 }
 function zoomTo(target,x=w/2,y=h/2){
  if(!loaded)return;
  const next=clamp(target,1,maxZoom()),factor=next/z;
  px=(px-(x-w/2))*factor+(x-w/2);py=(py-(y-h/2))*factor+(y-h/2);
  z=next;paint();
 }
 function fitView(){z=1;px=py=0;paint();}
 function ready(){
  if(!img.naturalWidth)return;loaded=true;img.hidden=false;status.hidden=true;
  info.textContent=`Context crop: ${img.naturalWidth} × ${img.naturalHeight} level-0 pixels`;
  setEnabled(true);measure();fitView();
 }
 function failed(){loaded=false;img.hidden=true;status.hidden=false;status.textContent='Unable to load original tissue context. Reload the analysis to retry.';info.textContent='Context unavailable';setEnabled(false);}
 setEnabled(false);
 img.addEventListener('load',ready,{once:true});img.addEventListener('error',failed,{once:true});
 if(img.complete){if(img.naturalWidth)ready();else failed();}
 nativeObserver=new ResizeObserver(measure);nativeObserver.observe(stage);
 minus.addEventListener('click',()=>zoomTo(z/1.3));plus.addEventListener('click',()=>zoomTo(z*1.3));
 fitButton.addEventListener('click',fitView);one.addEventListener('click',()=>zoomTo(1/fit));
 slider.addEventListener('input',()=>zoomTo(Math.pow(maxZoom(),Number(slider.value)/100)));
 stage.addEventListener('wheel',e=>{if(!loaded)return;e.preventDefault();const b=stage.getBoundingClientRect(),delta=e.deltaY*(e.deltaMode===1?16:e.deltaMode===2?h:1);zoomTo(z*Math.exp(clamp(-delta*.0025,-.7,.7)),e.clientX-b.left,e.clientY-b.top);},{passive:false});
 stage.addEventListener('dblclick',e=>{const b=stage.getBoundingClientRect();zoomTo(z*1.6,e.clientX-b.left,e.clientY-b.top);});
 stage.addEventListener('pointerdown',e=>{if(!loaded||drag||e.button!==0)return;stage.focus({preventScroll:true});drag={id:e.pointerId,x:e.clientX,y:e.clientY,px,py};stage.setPointerCapture(e.pointerId);stage.classList.add('native-dragging');});
 stage.addEventListener('pointermove',e=>{if(!drag||drag.id!==e.pointerId)return;px=drag.px+e.clientX-drag.x;py=drag.py+e.clientY-drag.y;paint();});
 const release=e=>{if(drag&&drag.id===e.pointerId){drag=null;stage.classList.remove('native-dragging');paint();}};
 stage.addEventListener('pointerup',release);stage.addEventListener('pointercancel',release);stage.addEventListener('lostpointercapture',release);
 stage.addEventListener('keydown',e=>{if(!loaded||e.target!==stage)return;const k=e.key;if(!['ArrowLeft','ArrowRight','ArrowUp','ArrowDown','+','=','-','Home'].includes(k))return;e.preventDefault();if(k==='Home')fitView();else if(k==='+'||k==='=')zoomTo(z*1.3);else if(k==='-')zoomTo(z/1.3);else{px+=k==='ArrowLeft'?64:k==='ArrowRight'?-64:0;py+=k==='ArrowUp'?64:k==='ArrowDown'?-64:0;paint();}});
}

async function init(){render();try{[library,experiments]=await Promise.all([api('/api/library'),api('/api/experiments')]);cases=library.slides;activeId=library.default_slide;const initial=location.hash.slice(1);page=initial in titles?initial:'review';await loadSaved();}catch(e){library=null;errorMessage=`Connection failed: ${e.message}. Start the Python service from the MetaSpot root.`;render();}}
init();
