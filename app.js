(() => {
  "use strict";
  // Accuracy is static HTML. Enhancing the published deltas does not require trace data.
  const resultTable=document.getElementById("main-results"), gainToggle=document.getElementById("show-gains");
  if(resultTable&&gainToggle){
    const annotations=Array.from(resultTable.querySelectorAll("td[data-gain]"),cell=>{
      const delta=document.createElement("small");
      delta.className="score-gain";delta.textContent=cell.dataset.gain;
      delta.setAttribute("aria-label",cell.dataset.gain+" percentage points over IO");cell.append(delta);
      return delta;
    });
    const update=()=>annotations.forEach(d=>{d.hidden=!gainToggle.checked;});
    gainToggle.addEventListener("change",update);update();document.getElementById("gain-control").hidden=false;
  }
  const cases = window.DHCG_TRACES;
  if (!Array.isArray(cases) || !cases.length) return;
  const $ = id => document.getElementById(id);
  const el = (tag, cls, value) => {const e=document.createElement(tag);if(cls)e.className=cls;if(value!=null)e.textContent=value;return e;};
  const svg = (tag, attrs={}, value) => {const e=document.createElementNS("http://www.w3.org/2000/svg",tag);for(const [k,v] of Object.entries(attrs))e.setAttribute(k,v);if(value!=null)e.textContent=value;return e;};
  const ds = [...new Set(cases.map(c=>c.dataset))], byName = new Map(cases.map(c=>[c.slug,c]));
  // Hand-picked from the archived edges (layer widths, routing, final sources
  // and pruning), not the question text or an assumed difficulty ranking.
  const picks={
    "MATH-500":["math-500-41","math-500-6","math-500-26","math-500-12","math-500-64"],
    "GSM8K":["gsm8k-42","gsm8k-2","gsm8k-8","gsm8k-40","gsm8k-31"],
    "GPQA":["gpqa-65","gpqa-17","gpqa-98","gpqa-56","gpqa-28"],
    "AIME":["aime-0","aime-5","aime-15","aime-2","aime-20"],
    "HumanEval":["humaneval-57","humaneval-1","humaneval-7","humaneval-42","humaneval-51"],
    "MBPP":["mbpp-49","mbpp-0","mbpp-36","mbpp-7","mbpp-64"],
    "MMLU-Pro":["mmlu-pro-56","mmlu-pro-26","mmlu-pro-21","mmlu-pro-29","mmlu-pro-8"]
  };
  const catalog=new Map(ds.map(name=>{
    const all=cases.filter(x=>x.dataset===name);
    const picked=(picks[name]||[]).map(id=>byName.get(id)).filter(x=>x&&x.dataset===name);
    const ordered=[...new Set([...picked,...all])];
    return [name,{featured:ordered.slice(0,5),all:ordered}];
  }));
  const motion=matchMedia("(prefers-reduced-motion: reduce)");
  const stepMs=2000, finalHoldMs=3200;
  let c=catalog.get(ds[0]).featured[0], showAll=false, step=0, selected=null, timer=null, wantsPlay=false, inView=false, allowAuto=!motion.matches;
  const end=()=>c.layers.length+1;
  const isFinal=()=>step===end();
  const group=()=>catalog.get(c.dataset)[showAll?"all":"featured"];
  const ref=n=>"L"+n.l+"·"+(n.i+1);
  const nodeOf=id=>c.nodes.find(n=>n.id===id);
  const shortID=()=>c.id.replace(/^MMLU_PRO:/,"").replace(/^MATH-500:test\//,"").replace(/^HumanEval:HumanEval\//,"HumanEval/").replace(/^GPQA:/,"").replace(/^GSM8K:/,"").replace(/\.json$/,"");
  const splitRole=name=>name.replace(/([a-z\d])([A-Z])/g,"$1 $2").replace(/([A-Z])([A-Z][a-z])/g,"$1 $2").replace(/_/g," ").trim();
  const archiveURL=()=>"#case="+encodeURIComponent(c.slug)+"&step="+step;
  const action=i=>i===0?"Question":i===1?"Init":i===end()?"Finalize":"Expand "+(i-1);
  const human=n=>n+" Worker"+(n===1?"":"s");
  const reasonLabels=["Read the question","Assign Worker roles"];
  const stageTitle=()=>reasonLabels[step]||(isFinal()?"Select final sources":"Build layer "+step);
  function announce(s){$("announce").textContent=s;}
  async function copy(text){
    try {if(navigator.clipboard&&window.isSecureContext){await navigator.clipboard.writeText(text);return true;}}catch{}
    const t=el("textarea","sr-only");t.value=text;document.body.append(t);const active=document.activeElement;t.focus();t.select();
    let ok=false;try{ok=document.execCommand("copy");}catch{}t.remove();if(active?.focus)active.focus();return ok;
  }
  $("copy-cite").addEventListener("click",async()=>{const b=$("copy-cite");const ok=await copy($("bib").textContent);b.textContent=ok?"Copied":"Select the BibTeX below";announce(ok?"BibTeX copied.":"Select and copy the BibTeX.");setTimeout(()=>b.textContent="Copy BibTeX",2400);});
  $("permalink").addEventListener("click",async ev=>{ev.preventDefault();stop();setHash();const ok=await copy(location.href);$("permalink").textContent=ok?"Link copied":"Link in address bar";announce(ok?"Case and step link copied.":"The address bar links to this case and step.");setTimeout(()=>$("permalink").textContent="Case link",2000);});
  function setHash(){try{history.replaceState(null,"",archiveURL());}catch{/* Local-file browsers can restrict replaceState. */} $("permalink").setAttribute("href",archiveURL());}
  function readHash(scroll){
    if(!location.hash.startsWith("#case="))return false;
    const p=new URLSearchParams(location.hash.slice(1));const item=byName.get(p.get("case"));
    if(!item){
      // Previously shared links to retired runs must not masquerade as another question.
      showAll=false;activate(catalog.get(ds[0]).featured[0],0,false,false);
      $("archive-notice").textContent="That run is not in this edition. Choose one of the available runs below.";
      $("archive-notice").hidden=false;
      try{history.replaceState(null,"","#explorer");}catch{}
      if(scroll)requestAnimationFrame(()=>$("explorer").scrollIntoView({block:"start",behavior:"instant"}));
      return true;
    }
    const raw=p.get("step");const exact=raw!==null&&/^\d+$/.test(raw);
    showAll=!catalog.get(item.dataset).featured.includes(item);
    activate(item,exact?+raw:0,false,!exact&&allowAuto);
    if(scroll)requestAnimationFrame(()=>$("explorer").scrollIntoView({block:"start",behavior:"instant"}));
    return true;
  }
  window.addEventListener("hashchange",()=>readHash(true));
  function addMath(target,expr){
    if(!window.katex){target.append(document.createTextNode(expr));return;}
    const m=el("span");
    try{window.katex.render(expr,m,{output:"mathml",throwOnError:true,strict:"ignore",trust:false,maxExpand:150});target.append(m);}
    catch{target.append(document.createTextNode(expr));}
  }
  function prose(target,s){
    const mark="\uE000";
    s=String(s).replace(/\\\$/g,mark).replace(/\\textcent/g,"¢").replace(/\\Delta([A-Za-z])/g,"Δ$1");
    const re=/\$\$([\s\S]+?)\$\$|\\\[([\s\S]+?)\\\]|\$([^$\n]+?)\$|\\\(([\s\S]+?)\\\)/g;let last=0;
    const plain=t=>target.append(document.createTextNode(t.replaceAll(mark,"$")));
    let m;while((m=re.exec(s))){plain(s.slice(last,m.index));addMath(target,m.slice(1).find(x=>x!=null));last=re.lastIndex;}plain(s.slice(last));
  }
  function prompt(){
    const box=$("prompt");box.replaceChildren();
    if(c.code){const p=el("pre","prompt-code",c.question);box.append(p);return;}
    const pieces=c.question.split(/\s+The options are:\s*/i);
    const body=el("p");prose(body,pieces[0]);box.append(body);
    if(pieces.length>1){
      const raw=pieces.slice(1).join(" ");const options=[...raw.matchAll(/(?:^|\s)\(([A-J])\)\s*([\s\S]*?)(?=\s\([A-J]\)\s|$)/g)];
      if(options.length){const list=el("ul","prompt-options");for(const [,a,b] of options){const li=el("li");li.append(el("b",null,a+"."));prose(li,b);list.append(li);}box.append(list);}
      else{const p=el("p");prose(p,raw);box.append(p);}
    }
  }
  const qLeads={
    "aime-0":"Find all bases b > 9 in which the two-digit number 17 divides 97, then add those bases.",
    "math-500-64":"Four points are sampled on a circle. What is the probability that the two chords joining the specified pairs intersect?",
    "mbpp-64":"Count the sublists that contain a chosen element at least once.",
  };
  function headline(){
    $("question-meta").textContent=c.dataset+"  /  "+shortID();$("case-title").textContent=c.title;
    const p=$("case-lead");p.replaceChildren();p.hidden=false;let text=c.lead||qLeads[c.slug];
    if(!text&&!c.code){
      const plain=c.question.split(/\s+The options are:\s*/i)[0].trim();
      if(plain.length<=315)text=plain;
    }
    if(!text&&c.code&&c.dataset==="MBPP")text=c.question.split(/\n/)[0];
    if(text)prose(p,text);else p.hidden=true;
    const original=$("original");
    original.hidden=c.restricted||Boolean(c.restated&&text&&text===c.question);
    original.querySelector("summary").textContent=c.restated?"Problem details":"Original question";
    original.open=!text&&!c.restricted;prompt();
  }
  function setupPicker(){
    const lst=group();const idx=lst.indexOf(c);const sel=$("case-choice");
    sel.replaceChildren(...lst.map((x,i)=>{const o=el("option",null,String(i+1).padStart(2,"0")+"  ·  "+x.title);o.value=x.slug;return o;}));
    sel.value=c.slug;$("case-count").textContent=(idx+1)+" / "+lst.length;
    const entry=catalog.get(c.dataset),toggle=$("case-scope");
    toggle.hidden=entry.all.length<=entry.featured.length;
    toggle.textContent=showAll?"Back to featured":"View all cases";
    toggle.setAttribute("aria-expanded",String(showAll));
    $("case-scope-label").textContent=showAll?"All cases":toggle.hidden?"":"Featured";
    for(const b of $("benches").children)b.setAttribute("aria-pressed",String(b.dataset.name===c.dataset));
  }
  function makeBenches(){
    for(const name of ds){const b=el("button",null,name);b.type="button";b.dataset.name=name;b.addEventListener("click",()=>{showAll=false;activate(catalog.get(name).featured[0],0,true);});$("benches").append(b);}
    $("archive-count").textContent=cases.length+" cases · "+ds.length+" benchmarks";
    $("case-choice").addEventListener("change",e=>activate(byName.get(e.target.value),0,true));
    $("case-scope").onclick=()=>{
      showAll=!showAll;
      const list=group();
      if(!list.includes(c))activate(list[0],0,true);
      else setupPicker(); // Changing the list must not restart the current replay.
      announce((showAll?"All ":"Featured ")+list.length+" "+c.dataset+" cases. Current question: "+c.title+".");
    };
    for(const [id,d] of [["prev-case",-1],["next-case",1]])$(id).onclick=()=>{const a=group();activate(a[(a.indexOf(c)+d+a.length)%a.length],0,true);};
  }
  function activate(item,s,link,auto=allowAuto){stop();c=item;step=Math.max(0,Math.min(end(),s));selected=null;$("archive-notice").hidden=true;setupPicker();headline();$("graph-scroll").scrollLeft=0;render();followLayer();if(link)setHash();if(auto&&!motion.matches&&!isFinal())start();announce(c.dataset+". "+c.title+". "+action(step));}
  function go(s,manual=true){
    const previous=step;
    if(manual)stop();step=Math.min(end(),Math.max(0,s));selected=null;render(previous);
    if(manual){setHash();announce(action(step)+". "+c.title);}followLayer();
  }
  function followLayer(){
    const box=$("graph-scroll"), canvas=$("graph").firstElementChild;
    if(!canvas||box.scrollWidth<=box.clientWidth+1)return;
    const spot=canvas.querySelector('[data-l="'+(isFinal()?"out":step)+'"]');
    if(spot){const a=box.getBoundingClientRect(),b=spot.getBoundingClientRect();if(b.right>a.right-16||b.left<a.left+16)box.scrollLeft+=b.left+b.width/2-a.left-a.width*.55;}
  }
  function playbackState(playing){const b=$("play");b.textContent=playing?"Pause":"Play";b.setAttribute("aria-label",playing?"Pause trace":"Play trace");b.setAttribute("aria-pressed",String(playing));}
  function syncPlayback(){
    const run=wantsPlay&&inView&&!document.hidden;
    if(run&&timer===null)timer=setTimeout(()=>{
      timer=null;
      go(isFinal()?0:step+1,false);
      syncPlayback();
    },isFinal()?finalHoldMs:stepMs);
    if(!run&&timer!==null){clearTimeout(timer);timer=null;}
    playbackState(run);
  }
  function stop(){wantsPlay=false;syncPlayback();}
  function start(){wantsPlay=true;syncPlayback();}
  $("next").onclick=()=>go(step+1);
  $("play").onclick=()=>{if(timer!==null){allowAuto=false;stop();return;}if(isFinal())go(0,false);allowAuto=!motion.matches;start();};
  $("restart").onclick=()=>{allowAuto=!motion.matches;go(0);start();};
  document.addEventListener("visibilitychange",syncPlayback);
  motion.addEventListener("change",()=>{allowAuto=!motion.matches;if(motion.matches){stop();clearFades();}});
  const watch=[document.querySelector(".trace-toolbar"),$("graph-scroll")];
  if("IntersectionObserver" in window){
    const visible=new Set();const observer=new IntersectionObserver(entries=>{
      for(const e of entries){if(e.isIntersecting&&e.intersectionRatio>=.15)visible.add(e.target);else visible.delete(e.target);}
      inView=visible.size>0;syncPlayback();
    },{threshold:[0,.15]});watch.forEach(n=>observer.observe(n));
  }else{const check=()=>{inView=watch.some(n=>{const r=n.getBoundingClientRect();return r.top<innerHeight&&r.bottom>0;});syncPlayback();};addEventListener("scroll",check,{passive:true});check();}
  function inspect(id,fromEvidence=false){
    stop();selected=id;graph();inspection();stageEvidence();
    announce(id==="OUT"?"Final generator selected.":id==="INPUT"?"Question selected.":splitRole(nodeOf(id).name)+" selected.");
    if(fromEvidence){const h=$("inspection").querySelector("h4");h.tabIndex=-1;h.focus({preventScroll:true});}
    else{const g=$("graph").querySelector('[data-id="'+id+'"]');if(g)g.focus({preventScroll:true});}
  }
  function bindNode(g,id){g.setAttribute("role","button");g.setAttribute("tabindex","0");g.setAttribute("aria-pressed",String(selected===id));g.setAttribute("data-id",id);
    g.addEventListener("click",()=>inspect(id));g.addEventListener("keydown",e=>{if(e.key==="Enter"||e.key===" "){e.preventDefault();inspect(id);}});}
  // Animate only the delta. The current graph remains authoritative and interactive.
  const fades=new Set();
  function clearFades(){for(const a of fades)a.cancel();fades.clear();}
  function fade(element,from,to,duration,delay=0){
    const a=element.animate([{opacity:from},{opacity:to}],{duration,delay,easing:"ease-out",fill:"backwards"});
    fades.add(a);a.finished.then(()=>fades.delete(a),()=>fades.delete(a));return a;
  }
  function graph(previous=null){
    clearFades();
    const old=$("graph").firstElementChild;
    const moving=old&&previous!==null&&previous!==step&&!motion.matches&&typeof old.animate==="function";
    const depth=c.layers.length, final=isFinal(),visible=Math.min(step,depth);
    // Coordinates remain stable across steps. Only already-executed roles and routes are drawn.
    const cols=depth+2, gx=126, margin=45, W=margin*2+(cols-1)*gx, H=Math.max(187,64*Math.max(...c.layers)+48);
    const midpoint=H/2+4, points=new Map([["INPUT",[margin,midpoint]],["OUT",[W-margin,midpoint]]]);
    for(const n of c.nodes)points.set(n.id,[margin+n.l*gx,midpoint+(n.i-(c.layers[n.l-1]-1)/2)*64]);
    const canvas=svg("svg",{viewBox:"0 0 "+W+" "+H,role:"group","aria-label":"Recorded collaboration graph, "+action(step),"data-layer":step});canvas.style.setProperty("--graph-min",Math.min(W,depth>=3?625:depth===2?440:340)+"px");
    canvas.append(svg("rect",{x:margin+step*gx-37,y:5,width:74,height:H-12,rx:7,class:"active-column","aria-hidden":"true"}));
    const defs=svg("defs");for(const [id,color] of [["ink","#618675"],["off","#94a295"]]){const m=svg("marker",{id:"head-"+id,viewBox:"0 0 8 8",refX:6,refY:4,markerWidth:5,markerHeight:5,orient:"auto"});m.append(svg("path",{d:"M0 0L7 4L0 8",fill:"none",stroke:color,"stroke-width":1.3}));defs.append(m);}canvas.append(defs);
    const col=(i,label)=>{const x=margin+i*gx;canvas.append(svg("line",{x1:x,y1:28,x2:x,y2:H-12,class:"graph-guide","data-stage":i}),svg("text",{x,y:17,class:"graph-col","data-stage":i},label));};
    col(0,"INPUT");for(let l=1;l<=visible;l++)col(l,"LAYER "+l);if(final)col(depth+1,"OUTPUT");
    const edge=(a,b,off,isInput)=>{const [x1,y1]=points.get(a),[x2,y2]=points.get(b);const r=19;
      const atStep=!selected&&(b==="OUT"?final:nodeOf(b).l===step);
      const focused=selected===a||selected===b;
      canvas.append(svg("path",{class:"graph-edge"+(off?" off":"")+(isInput?" input":"")+(focused?" selected-route":atStep?" recent-route":""),"data-from":a,"data-to":b,d:"M"+(x1+r)+" "+y1+" C"+(x1+gx*.55)+" "+y1+", "+(x2-gx*.55)+" "+y2+", "+(x2-r-2)+" "+y2,"marker-end":"url(#head-"+(off?"off":"ink")+")"}));};
    for(const n of c.nodes.filter(n=>n.l===1&&visible))edge("INPUT",n.id,final&&!n.kept,true);
    for(const [a,b] of c.edges){
      const target=nodeOf(b);
      if(b==="OUT"?!final:target.l>visible)continue;
      edge(a,b,final&&(!nodeOf(a).kept||(target&&!target.kept)),false);
    }
    const endpoint=(id,label,l)=>{
      const [x,y]=points.get(id);const g=svg("g",{class:"endpoint"+(id==="OUT"?" end":""),transform:"translate("+x+" "+y+")","aria-label":label,"data-l":l});
      g.append(svg("rect",{x:-22,y:-23,width:44,height:55,class:"hit"}),svg("rect",{x:-14,y:-14,width:28,height:28,rx:6,class:"shape"}),svg("path",{class:"icon",d:id==="OUT"?"m-6 0 4 4 8-9":"M-6 -4h12m-12 4h10m-10 4h7"}),svg("text",{y:29,class:"node-word"},label));bindNode(g,id);canvas.append(g);
    };
    endpoint("INPUT","Question",0);
    for(const n of c.nodes.filter(n=>n.l<=visible)){
      const [x,y]=points.get(n.id), off=final&&!n.kept, name=splitRole(n.name);
      const g=svg("g",{class:"node"+(off?" off":"")+(selected===n.id?" selected":"")+(n.l===step?" this-layer":""),transform:"translate("+x+" "+y+")","aria-label":ref(n)+" "+name+(off?", pruned":""),"data-l":n.l});
      g.append(svg("title",{},ref(n)+" · "+n.name+(off?" · pruned":"")+" — "+n.note),svg("rect",{x:-49,y:-21,width:98,height:54,rx:5,class:"hit"}),svg("circle",{r:14,class:"shape"}),svg("text",{y:3.6,class:"inside"},off?"×":String(n.i+1).padStart(2,"0")));
      // The two-line label is shorthand; the inspector holds the exact role name.
      const words=name.split(" ");let label=words.slice(0,2).join(" ");
      if(label.length>18)label=words[0];if(label.length>17)label=label.slice(0,15)+"…";
      g.append(svg("text",{y:29,class:"node-word"},label));bindNode(g,n.id);canvas.append(g);
    }
    if(final)endpoint("OUT","Generator","out");
    if(step===0)canvas.append(svg("text",{x:margin+gx*.84,y:midpoint+3,fill:"#596e5e","font-size":12},"Waiting for INIT"));
    // Assign each mark its first visible stage, including edges that skip layers.
    for(const mark of canvas.querySelectorAll("[data-l], [data-to]")){
      const to=mark.dataset.to;
      mark.dataset.stage=to?(to==="OUT"?end():nodeOf(to).l):(mark.dataset.l==="out"?end():mark.dataset.l);
    }
    $("graph").replaceChildren(canvas);
    if(moving){
      if(step>previous){
        for(const mark of canvas.querySelectorAll("[data-stage]")){
          if(+mark.dataset.stage>previous)fade(mark,0,1,360,mark.matches(".node,.endpoint")?70:0);
        }
      }else{
        // On replay/rewind, retain only disappearing marks as decorative pixels.
        const ghost=svg("g",{"aria-hidden":"true","pointer-events":"none",inert:""});
        for(const mark of old.querySelectorAll(":scope > [data-stage]")){
          if(+mark.dataset.stage<=step)continue;
          const copy=mark.cloneNode(true);
          for(const attr of ["tabindex","role","aria-pressed","data-stage","data-id","data-l","data-from","data-to"])copy.removeAttribute(attr);
          ghost.append(copy);
        }
        if(ghost.childElementCount){canvas.append(ghost);const done=()=>ghost.remove();fade(ghost,1,0,250).finished.then(done,done);}
      }
      fade(canvas.querySelector(".active-column"),0,.65,280);
      fade($("stage-heading"),.55,1,240);
      fade($("inspection"),.55,1,260);
      if(step>0)fade($("stage-evidence"),.55,1,260);
      if(final)fade($("outcome"),0,1,320);
    }
    const visibleCount=c.nodes.filter(n=>n.l<=visible).length;
    $("board-step").textContent=human(visibleCount)+" called";
  }
  function inspection(){
    const box=$("inspection");box.replaceChildren();
    function top(eyebrow,title,text){
      box.append(el("div","micro",eyebrow),el("h4",null,title));
      if(text){const p=el("p");prose(p,text);box.append(p);}
    }
    function data(s){box.append(el("div","inspection-data",s));}
    function label(s){box.append(el("div","inspection-label",s));}
    function reset(){const b=el("button","inspect-button","Back to stage evidence");b.type="button";b.onclick=()=>{selected=null;graph();inspection();stageEvidence();const h=$("inspection").querySelector("h4");h.tabIndex=-1;h.focus({preventScroll:true});};box.append(b);}
    if(selected==="INPUT"){top("Input","Benchmark question",c.lead||c.title);data("Original item · "+c.id);reset();return;}
    if(selected==="OUT"){top("Generator","Final synthesis","The Generator received the selected final sources and produced the answer scored below.");data("Received from "+c.edges.filter(e=>e[1]==="OUT").map(e=>ref(nodeOf(e[0]))).join(", "));reset();return;}
    if(selected){
      const n=nodeOf(selected);top("Worker · "+ref(n),splitRole(n.name),"");
      const b=el("p",null,n.note);label(c.restricted?"Anonymous candidate":"Worker response · summary");box.append(b);
      if(n.testFeedback){label("Recorded public-test feedback");box.append(el("p",null,n.testFeedback));}
      if(n.excerpt){const details=el("details","code-peek");details.append(el("summary",null,"Worker code excerpt"),el("pre",null,n.excerpt));box.append(details);}
      if(n.job){label("Assignment");const p=el("p");prose(p,n.job);box.append(p);}
      const parents=c.edges.filter(([,b])=>b===n.id).map(([a])=>ref(nodeOf(a)));
      data("Input: "+(parents.length?parents.join(", "):"original question")+(isFinal()?"  ·  "+(n.kept?"On a final path":"Pruned from the final path"):""));reset();return;
    }
    top("Planner · "+(step===0?"Input":step===1?"INIT":isFinal()?"FINALIZE":"EXPAND"),"Decision record",step===0?"The Planner starts with the original question. No Worker has been called.":c.steps[step-1]);
    if(step===0){data("Next action · INIT");return;}
    if(isFinal()){
      const count=c.nodes.filter(n=>!n.kept).length, sources=c.edges.filter(e=>e[1]==="OUT");
      data("Selected "+sources.map(([a])=>ref(nodeOf(a))).join(", ")+". "+count+" of "+c.nodes.length+" executed roles "+(count===1?"is":"are")+" off the final path.");
    }
  }
  function stageEvidence(){
    const box=$("stage-evidence");box.replaceChildren();box.hidden=step===0||Boolean(selected);if(box.hidden)return;
    const last=isFinal(), indexes=last?c.edges.filter(([,b])=>b==="OUT").map(([a])=>a):[];
    const roles=last?indexes.map(nodeOf):c.nodes.filter(n=>n.l===step);
    box.append(el("div","micro",last?"Evidence sent to the Generator":c.restricted?"Anonymous Worker outputs":"Worker responses · in brief"));
    function cards(nodes){
      const list=el("ul","evidence-list");
      for(const n of nodes){
        const li=el("li"),b=el("button","evidence-item");b.type="button";b.dataset.id=n.id;b.setAttribute("aria-label","Inspect "+splitRole(n.name)+", "+ref(n));
        const head=el("span","evidence-head");head.append(el("span","evidence-id",ref(n)),el("span","evidence-role",splitRole(n.name)));
        b.append(head,el("span","evidence-note",n.note));
        if(n.testFeedback)b.append(el("span","evidence-check","Public test · "+n.testFeedback));
        b.onclick=()=>inspect(n.id,true);li.append(b);list.append(li);
      }
      return list;
    }
    box.append(cards(roles));
    if(last){
      const omitted=c.nodes.filter(n=>!n.kept);
      if(omitted.length){
        const details=el("details","other-evidence");
        details.append(el("summary",null,"Pruned Worker responses ("+omitted.length+")"),cards(omitted));box.append(details);
      }
    }
  }
  function answerContent(node,raw){
    const s=String(raw);if(s==="INVALID"){node.textContent="Unparsed output";return;}
    if(s.includes("\\")||/^\d+_\d+$/.test(s))addMath(node,s);else node.textContent=s;
  }
  function outcome(){
    const wrap=$("outcome");wrap.hidden=!isFinal();wrap.replaceChildren();if(wrap.hidden)return;
    const grid=el("div","outcome-grid");
    const result=c.outcome, item=el("div"), value=el("b");item.append(el("span","micro","DHCG final answer"));
    answerContent(value,result.answer??(c.code?(result.correct?"Passed benchmark tests":"Failed benchmark tests"):(result.correct?"Correct":"Incorrect")));item.append(value);
    item.append(el("span",result.correct?"verdict right":"verdict wrong",c.code||c.restricted?"Final benchmark evaluation":result.correct?"Correct":"Incorrect"));grid.append(item);
    if(result.reference!=null){const refItem=el("div"),v=el("b");refItem.append(el("span","micro","Reference answer"));answerContent(v,result.reference);refItem.append(v,el("span","ref","Benchmark key"));grid.append(refItem);}
    wrap.append(grid);
  }
  function render(previous=null){
    graph(previous);inspection();stageEvidence();outcome();const container=$("steps");container.replaceChildren();
    $("stage-heading").textContent=stageTitle();
    for(let i=0;i<=end();i++){
      const b=el("button",i<step?"past":""),name=i===0?"Input":i===1?"Init":i===end()?"Finalize":"Expand";b.type="button";
      b.append(el("span","stage-number",String(i+1).padStart(2,"0")),el("span","stage-name",name),el("span","stage-detail",i===0?"Question":i===end()?"Generator":"Layer "+i));
      b.setAttribute("aria-label","Stage "+(i+1)+" of "+(end()+1)+": "+action(i));if(i===step)b.setAttribute("aria-current","step");
      b.addEventListener("click",()=>{go(i);container.children[i].focus({preventScroll:true});});container.append(b);
    }
    $("next").disabled=isFinal();$("permalink").setAttribute("href",archiveURL());
  }
  $("steps").addEventListener("keydown",event=>{
    const i=Array.from($("steps").children).indexOf(event.target);if(i<0)return;
    const next={ArrowRight:Math.min(end(),i+1),ArrowLeft:Math.max(0,i-1),Home:0,End:end()}[event.key];
    if(next===undefined)return;event.preventDefault();go(next);$("steps").children[next].focus({preventScroll:true});
  });
  makeBenches();if(!readHash(true))activate(c,0,false);
})();
