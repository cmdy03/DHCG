(() => {
  "use strict";
  const data=window.DHCG_PLOT_DATA;
  if(!data)return;
  const NS="http://www.w3.org/2000/svg";
  const svg=(name,attrs={},label)=>{const e=document.createElementNS(NS,name);for(const [k,v] of Object.entries(attrs))e.setAttribute(k,v);if(label!=null)e.textContent=label;return e;};
  const html=(name,cls,text)=>{const e=document.createElement(name);if(cls)e.className=cls;if(text!=null)e.textContent=text;return e;};
  const fmt=n=>n.toLocaleString("en-US");
  function reading(card,title,pairs){
    const dl=html("dl");for(const [label,value] of pairs){dl.append(html("dt",null,label),html("dd",null,value));}
    card.querySelector(".reading").replaceChildren(html("strong",null,title),dl);
  }
  function buttons(host,labels,act){
    host.replaceChildren();
    return labels.map((label,i)=>{const b=html("button",null,label);b.type="button";b.onclick=()=>act(i);host.append(b);return b;});
  }
  function pressed(buttons,i){buttons.forEach((b,j)=>b.setAttribute("aria-pressed",String(j===i)));}
  // Supplement Table 5, reordered for the selector. Last column is the
  // distinct three-benchmark average printed in main-paper Table 3.
  const plannerFilters=["7-task average","MBPP","HumanEval","GPQA","MMLU-Pro","MATH-500","AIME 2025","GSM8K","3-task average"];
  const planners=[
    ["Qwen3-8B (trained)",73.43,84.36,93.13,55.89,68.00,88.73,30.00,93.93,60.79],
    ["DeepSeek-V4-Pro",74.03,83.97,91.35,60.61,69.48,89.33,28.89,94.56,60.78],
    ["GPT-5.4-mini",73.11,84.16,89.57,58.59,69.24,87.13,28.89,94.22,60.76],
    ["MaAS reference",70.66,82.01,89.82,49.83,63.86,87.33,28.89,92.89,58.25]
  ];
  // Supplement Table 6 gives DHCG means for the same six Worker tasks as Fig. 3.
  // Do not import GSM8K from another experiment or use a gain averaged over a different baseline.
  const workerMean="6-task average";
  const workers=[...data.workers,[workerMean,83.10,77.09]];
  // Fig. 3 annotations, not differences recomputed from rounded scores.
  // The authors corrected the DeepSeek / HumanEval label against Sheet1!C3:C4.
  const gains={"MBPP":[13.19,14.96],"HumanEval":[.77,3.82],"MMLU-Pro":[1.43,1.86],"MATH-500":[1.80,.60],"GPQA":[5.05,2.53],"AIME":[6.66,6.66]};
  function bars(cardId,filters,rows,initialFilter,worker){
    const card=document.getElementById(cardId);let f=initialFilter,active=0;
    const tabs=buttons(card.querySelector(".filter"),filters,i=>{f=i;update();});
    const bars=rows.map(([label],i)=>{
      const b=html("button","bar-row");b.type="button";b.onclick=()=>{active=i;update();};
      const track=html("span","bar-track");track.append(html("i"));
      b.append(html("span","bar-label",label),html("span","bar-number"),track);card.querySelector(".bars").append(b);return b;
    });
    function update(){
      pressed(tabs,f);pressed(bars,active);
      rows.forEach(([label,...values],i)=>{const b=bars[i],n=values[f];b.querySelector("i").style.width=n+"%";b.querySelector(".bar-number").textContent=n.toFixed(2)+"%";b.setAttribute("aria-label",label+", "+filters[f]+", "+n.toFixed(2)+"% accuracy");});
      const [label,...values]=rows[active],n=values[f];
      const pairs=worker?[["DHCG accuracy",n.toFixed(2)+"%"],label===workerMean?["Benchmarks averaged","6"]:["Gain vs. same-model baseline","+"+gains[label][f].toFixed(2)+" pp"]]:[["Accuracy",n.toFixed(2)+"%"],["Difference vs. MaAS",active===3?"Reference":(n>=planners[3][f+1]?"+":"")+(n-planners[3][f+1]).toFixed(2)+" pp"]];
      reading(card,label+" · "+filters[f],pairs);
    }
    update();
  }
  bars("planner-plot",plannerFilters,planners,0,false);
  bars("worker-plot",["DeepSeek-V4-Pro","GPT-5.4-mini"],workers,0,true);

  function plot(container,width,height,name){
    const s=svg("svg",{viewBox:"0 0 "+width+" "+height,role:"group","aria-label":name});container.replaceChildren(s);return s;
  }
  function axis(s,x1,y1,x2,y2,cls="axis"){s.append(svg("line",{x1,y1,x2,y2,class:cls}));}
  function label(s,x,y,title,anchor="start",cls="tick"){s.append(svg("text",{x,y,"text-anchor":anchor,class:cls},title));}
  function mark(s,x,y,name,i,act,variant){
    const g=svg("g",{class:"plot-point "+variant,transform:"translate("+x+" "+y+")",role:"button",tabindex:"0","aria-label":name,"data-i":i});
    g.append(svg("title",{},name),svg("circle",{r:16,class:"hit"}),svg("circle",{r:10,class:"halo"}));
    g.append(variant==="dhcg"?svg("path",{d:"M0 -6 L6 0 L0 6 L-6 0Z",class:"dot"}):svg("circle",{r:4.8,class:"dot"}));
    g.onclick=()=>act(i);g.onkeydown=e=>{if(e.key==="Enter"||e.key===" "){e.preventDefault();act(i);}};
    s.append(g);return g;
  }
  function highlight(c,i){
    for(const n of c.querySelectorAll(".plot-point"))n.setAttribute("aria-pressed",String(+n.dataset.i===i));
  }
  function responsive(canvas,draw){
    let last=0;const paint=()=>{const width=Math.max(260,Math.round(canvas.getBoundingClientRect().width));if(width!==last){last=width;draw(width);}};
    if("ResizeObserver" in window)new ResizeObserver(paint).observe(canvas);else window.addEventListener("resize",paint);
    paint();return ()=>draw(last||320);
  }
  {
    const card=document.getElementById("cost-plot"),canvas=card.querySelector(".canvas");
    const names=["MATH-500","MMLU-Pro"];let dataset=0,active=data.cost.length-1;
    const lists=buttons(card.querySelector(".keylist"),data.cost.map(row=>row[0]),select);
    const tabs=buttons(card.querySelector(".filter"),names,i=>{dataset=i;redraw();});
    function select(i){
      active=i;pressed(lists,i);highlight(canvas,i);
      const [name,t0,t1,a0,a1]=data.cost[i];reading(card,name+" · "+names[dataset],[["Total tokens",fmt([t0,t1][dataset])],["Accuracy",[a0,a1][dataset].toFixed(2)+"%"]]);
    }
    const redraw=responsive(canvas,width=>{
      const h=252,left=40,right=width-18,top=33,bottom=h-44;
      const xmax=dataset?40:22,ymin=dataset?55:83,ymax=dataset?70:90;
      const xx=v=>left+v/xmax*(right-left),yy=v=>bottom-(v-ymin)/(ymax-ymin)*(bottom-top);
      const s=plot(canvas,width,h,names[dataset]+": total token cost and accuracy");
      label(s,left,15,"Accuracy (%)","start","axis-name");
      for(const v of dataset?[55,60,65,70]:[83,85,87,89]){axis(s,left,yy(v),right,yy(v),"gridline");label(s,left-9,yy(v)+4,v,"end");}
      axis(s,left,top,left,bottom);axis(s,left,bottom,right,bottom);
      for(const v of dataset?[0,10,20,30,40]:[0,5,10,15,20]){axis(s,xx(v),bottom,xx(v),bottom+4);label(s,xx(v),bottom+19,v,"middle");}
      label(s,(left+right)/2,h-3,"Total tokens (millions)","middle","axis-name");
      const centers=data.cost.map(([name,t0,t1,a0,a1],i)=>{
        const t=[t0,t1][dataset],a=[a0,a1][dataset],x=xx(t/1e6),y=yy(a);mark(s,x,y,name+": "+fmt(t)+" tokens, "+a.toFixed(2)+"% accuracy",i,select,name==="DHCG"?"dhcg":"peer");return {x,y,i};
      });
      // Neighboring methods can be closer than a touch target. Pick the nearest
      // visible center rather than whichever transparent hit area was drawn last.
      s.addEventListener("click",ev=>{
        if(!ev.detail)return;
        const pt=new DOMPoint(ev.clientX,ev.clientY).matrixTransform(s.getScreenCTM().inverse());
        const nearest=centers.map(m=>[Math.hypot(m.x-pt.x,m.y-pt.y),m.i]).sort((a,b)=>a[0]-b[0])[0];
        if(nearest[0]<=18){ev.stopPropagation();select(nearest[1]);}
      },true);
      pressed(tabs,dataset);select(active);
    });
  }
  {
    const card=document.getElementById("scale-plot"),canvas=card.querySelector(".canvas");let active=4;
    const lists=buttons(card.querySelector(".keylist"),data.levels.map(r=>r[0]),select);
    function select(i){
      active=i;pressed(lists,i);highlight(canvas,i);
      for(const line of canvas.querySelectorAll(".crosshair")){line.setAttribute("x1",line.dataset["p"+i]);line.setAttribute("x2",line.dataset["p"+i]);}
      const [name,calls,depth]=data.levels[i];reading(card,name,[["Avg. Worker calls",calls.toFixed(4)],["Avg. graph depth",depth.toFixed(4)]]);
    }
    responsive(canvas,width=>{
      const h=285,left=40,right=width-20,xx=i=>left+i*(right-left)/4;
      const s=plot(canvas,width,h,"Worker calls and graph depth by MATH-500 difficulty");
      [[1,"Worker calls",2.4,3.5,[2.4,2.9,3.4],30,110],[2,"Graph depth",1,1.4,[1,1.2,1.4],165,245]].forEach(([col,name,min,max,ticks,top,bottom])=>{
        const yy=v=>bottom-(v-min)/(max-min)*(bottom-top);
        label(s,left,top-13,name+" (average)","start","axis-name");
        ticks.forEach(v=>{axis(s,left,yy(v),right,yy(v),"gridline");label(s,left-8,yy(v)+4,v.toFixed(1),"end");});
        const line=svg("line",{y1:top,y2:bottom,class:"crosshair"});data.levels.forEach((_,i)=>line.dataset["p"+i]=xx(i));s.append(line);
        s.append(svg("polyline",{points:data.levels.map((r,i)=>xx(i)+","+yy(r[col])).join(" "),class:"series series-"+col}));
        data.levels.forEach((r,i)=>mark(s,xx(i),yy(r[col]),r[0]+", average "+name.toLowerCase()+" "+r[col].toFixed(4),i,select,"metric-"+col));
      });
      data.levels.forEach((r,i)=>label(s,xx(i),h-14,width<400?"L"+(i+1):r[0],"middle"));select(active);
    });
  }
})();
