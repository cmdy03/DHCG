(() => {
  "use strict";
  const card=document.getElementById("route-gallery");
  if(!card||!Array.isArray(window.DHCG_TRACES))return;
  const archive=new Map(window.DHCG_TRACES.map(c=>[c.slug,c]));
  // Short presentation labels only. All nodes, routes, layer widths and pruning
  // come from the successful recorded case; the gallery never infers an edge.
  const slides=[
    ["mbpp-49","One branch reaches the answer.","MBPP / 445","Nested tuple multiplication",
      ["Validation","Multiply","Type repair","Handle nesting","Restore shape"]],
    ["math-500-41","Two counts get a second look.","MATH-500 / 389","Does topping order change a pizza?",
      ["Count pairs","Count orders","Check order","Clarify rule"]],
    ["gsm8k-42","Three counts, one resolver.","GSM8K / 1247","The bead in a bag of marbles",
      ["Track loss","Track finds","Spot bead","Resolve count"]],
    ["aime-15","One coordinate changes the area.","AIME / 15","Measuring a triangle from a line of points",
      ["Set axes","Locate G","Find area"]],
    ["gpqa-28","Three layers narrow to one.","GPQA / 3 layers","Reconciling anonymous candidates",
      ["Worker 1.1","Worker 1.2","Worker 1.3","Worker 2.1","Worker 2.2","Worker 3.1"]],
    ["mmlu-pro-21","One layer is enough.","MMLU-Pro / Chemistry","The heat needed to warm water",
      ["Find mass","Find heat","Convert units"]]
  ].map(([slug,title,tag,caption,labels])=>({c:archive.get(slug),title,tag,caption,labels}))
    .filter(s=>s.c?.outcome?.correct&&s.c.nodes.length===s.labels.length);
  if(slides.length<2)return; // Keep the static, usable first illustration.
  const $=sel=>card.querySelector(sel),chart=$(".cover-chart"),h=$("h2"),caption=$(".cover-cap"),tag=$(".case-tag"),replay=$("figcaption a");
  const bar=$(".gallery-controls"),pager=$(".gallery-pages"),toggle=$(".gallery-motion");
  const motion=matchMedia("(prefers-reduced-motion: reduce)");
  let index=0,auto=!motion.matches,visible=false,hover=false,timer=null,explicit=false,lastWidth=0;
  const ns="http://www.w3.org/2000/svg";
  function elem(tag,attrs={},label){const e=document.createElementNS(ns,tag);for(const [k,v] of Object.entries(attrs))e.setAttribute(k,v);if(label!==undefined)e.textContent=label;return e;}
  function draw(){
    const {c,labels}=slides[index],w=Math.max(222,Math.round(chart.getBoundingClientRect().width)||460),H=196;
    const left=w<330?35:45,right=w-(w<330?31:43),stepX=(right-left)/c.layers.length;
    const end={x:right,y:99},positions=new Map([["OUT",end]]),byId=new Map(c.nodes.map(n=>[n.id,n]));
    const s=elem("svg",{viewBox:"0 0 "+w+" "+H,role:"img","aria-labelledby":"gallery-svg-title gallery-svg-desc"});
    const pruned=c.nodes.filter(n=>!n.kept).length;
    s.append(elem("title",{id:"gallery-svg-title"},slides[index].title),elem("desc",{id:"gallery-svg-desc"},c.layers.join(", ")+" Workers in successive layers. "+pruned+" pruned. A dashed circle and cross mark a Worker outside the final path."));
    const defs=elem("defs");
    for(const [id,color] of [["on","#35776c"],["off","#858e84"]]){
      const m=elem("marker",{id:"gallery-head-"+id,viewBox:"0 0 8 8",refX:6,refY:4,markerWidth:5,markerHeight:5,orient:"auto"});
      m.append(elem("path",{d:"M0 0L7 4L0 8",fill:"none",stroke:color,"stroke-width":1.3}));defs.append(m);
    }
    s.append(defs);
    for(let l=0;l<=c.layers.length;l++){
      const x=left+l*stepX;s.append(elem("line",{x1:x,x2:x,y1:24,y2:H-13,class:"guides"}),elem("text",{x,y:15,class:"col-label"},l===c.layers.length?"OUT":"L"+(l+1)));
    }
    const move=(x,y)=>"translate("+x+" "+y+")";
    for(const n of c.nodes){
      const count=c.layers[n.l-1],y=99+(n.i-(count-1)/2)*(count===3?55:74);
      positions.set(n.id,{x:left+(n.l-1)*stepX,y});
    }
    for(const [a,b] of c.edges){
      const p=positions.get(a),q=positions.get(b),off=!byId.get(a).kept||(b!=="OUT"&&!byId.get(b).kept);
      const x=p.x+14,ex=q.x-(b==="OUT"?21:17),mid=(x+ex)/2;
      s.append(elem("path",{d:"M"+x+" "+p.y+"C"+mid+" "+p.y+" "+mid+" "+q.y+" "+ex+" "+q.y,class:off?"cover-unused":"cover-line","marker-end":"url(#gallery-head-"+(off?"off":"on")+")","data-route":a+">"+b}));
    }
    function label(g,str,wrap){
      const words=wrap&&str.includes(" ")?[str.slice(0,str.lastIndexOf(" ")),str.slice(str.lastIndexOf(" ")+1)]:[str];
      const t=elem("text",{class:"cover-label",y:25});words.forEach((v,j)=>t.append(elem("tspan",{x:0,dy:j?12:0},v)));g.append(t);
    }
    c.nodes.forEach((n,i)=>{
      const {x,y}=positions.get(n.id),g=elem("g",{transform:move(x,y),"data-worker":n.id,"data-kept":n.kept});
      g.append(elem("title",{},n.name+(n.kept?"":" · pruned")),elem("circle",{r:12,class:n.kept?"circ-kept":"circ-unused"}));
      g.append(n.kept?elem("circle",{r:3,fill:"#f4f8ef"}):elem("path",{d:"m-4 -4 8 8m0-8-8 8",class:"cross",fill:"none"}));
      label(g,labels[i],stepX<105&&labels[i].length>9);s.append(g);
    });
    const out=elem("g",{transform:move(end.x,end.y)});out.append(elem("rect",{x:-14,y:-14,width:28,height:28,rx:6,fill:"#233c35"}),elem("path",{d:"m-7 0 5 5 9-11",fill:"none",stroke:"#fff","stroke-width":2,"stroke-linecap":"round","stroke-linejoin":"round"}));label(out,"Generate",false);s.append(out);
    chart.replaceChildren(s);lastWidth=w;
  }
  const buttons=slides.map((slide,i)=>{
    const b=document.createElement("button");b.type="button";b.title=slide.title;b.setAttribute("aria-label","Show example "+(i+1)+": "+slide.title);
    b.addEventListener("click",()=>select(i,true));pager.append(b);return b;
  });
  function clock(){
    clearTimeout(timer);timer=null;
    if(auto&&visible&&!document.hidden&&(!hover||explicit))timer=setTimeout(()=>select((index+1)%slides.length,false),6200);
    toggle.textContent=auto?"Pause":"Play";toggle.setAttribute("aria-label",auto?"Pause graph rotation":"Play graph rotation");
  }
  function select(i,manual,animate=true){
    if(manual){auto=false;explicit=false;}
    index=i;const s=slides[i];card.dataset.case=s.c.slug;
    h.textContent=s.title;tag.textContent=s.tag;caption.textContent=s.caption;replay.setAttribute("href","#case="+encodeURIComponent(s.c.slug));
    $(".gallery-counter").textContent=String(i+1).padStart(2,"0")+" / "+String(slides.length).padStart(2,"0");
    buttons.forEach((b,j)=>{if(j===i)b.setAttribute("aria-current","true");else b.removeAttribute("aria-current");});
    draw();
    if(animate&&!motion.matches&&chart.animate)for(const e of [h,chart,tag,caption])e.animate([{opacity:.22,transform:"translateY(3px)"},{opacity:1,transform:"translateY(0)"}],{duration:280,easing:"ease-out"});
    if(manual)$(".gallery-announce").textContent="Example "+(i+1)+" of "+slides.length+". "+s.title;
    clock();
  }
  toggle.onclick=()=>{auto=!auto;explicit=auto;clock();};
  // A second click on the same fragment does not fire the browser's hashchange.
  replay.addEventListener("click",e=>{
    if(!e.ctrlKey&&!e.metaKey&&!e.altKey&&!e.shiftKey&&location.hash===replay.hash){
      e.preventDefault();window.dispatchEvent(new Event("hashchange"));
    }
  });
  pager.onkeydown=e=>{
    const j=buttons.indexOf(e.target);if(j<0)return;
    const i={ArrowRight:(j+1)%slides.length,ArrowLeft:(j+slides.length-1)%slides.length,Home:0,End:slides.length-1}[e.key];
    if(i!==undefined){e.preventDefault();buttons[i].focus();select(i,true);}
  };
  card.addEventListener("pointerenter",e=>{if(e.pointerType==="mouse"){hover=true;explicit=false;clock();}});
  card.addEventListener("pointerleave",()=>{hover=false;explicit=false;clock();});
  card.addEventListener("focusin",e=>{if(e.target!==toggle){auto=false;explicit=false;clock();}});
  document.addEventListener("visibilitychange",clock);
  motion.addEventListener("change",()=>{if(motion.matches){auto=false;explicit=false;clock();}});
  card.setAttribute("aria-roledescription","carousel");bar.hidden=false;select(0,false,false);
  if("IntersectionObserver" in window){new IntersectionObserver(([entry])=>{visible=entry.isIntersecting&&entry.intersectionRatio>=.25;clock();},{threshold:[0,.25]}).observe(card);}
  else{visible=true;clock();}
  if("ResizeObserver" in window)new ResizeObserver(()=>{if(Math.abs(chart.getBoundingClientRect().width-lastWidth)>1)draw();}).observe(chart);
})();
