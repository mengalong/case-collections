export default function component({parentElement: root, data, setTriggerValue}) {
 const $=id=>root.querySelector("#"+id), N=data.size, canvases=[...root.querySelectorAll("canvas")];
 const ctrl = new AbortController(), listen=(el,name,fn)=>el.addEventListener(name,fn,{signal:ctrl.signal});
 let z=1,x=0,y=0,cursor=null,locked=false,drag=null, stopped=false;
 const load=async src=>{const img=new Image();img.src=src;await img.decode();return img};
 const layer=()=>{const c=document.createElement("canvas");c.width=c.height=N;return c.getContext("2d",{willReadFrequently:true})};
 const binary=async(src)=>{const c=layer();c.drawImage(await load(src),0,0);const a=c.getImageData(0,0,N,N).data;return Uint8Array.from({length:N*N},(_,i)=>a[4*i]>127)};
 const clone=o=>JSON.parse(JSON.stringify(o));
 (async()=>{
 const [photos,old,initial,allowed,original,model,reference,truth,dirTruth]=await Promise.all([
  Promise.all(data.photos.map(load)),...["old","current","allowed","original","model","reference","truth","directionalTruth"].map(k=>binary(data[k]))]);
 if(stopped)return;
 let state=initial.slice(), rings=clone(data.rings), undo=[], redo=[], holes=null, holeCount=0, changed=false, ops=[];
 let historyLayer=layer(), reviewLayer=layer(), outlines=new Path2D();
 $("current-title").textContent=data.code+" · "+data.kind;
 function pixelPath(a){
   const path=new Path2D();
   for(let r=0;r<N;r++)for(let c=0;c<N;c++){const i=r*N+c;if(!a[i])continue;
     if(r===0||!a[i-N]){path.moveTo(c,r);path.lineTo(c+1,r);}
     if(r===N-1||!a[i+N]){path.moveTo(c,r+1);path.lineTo(c+1,r+1);}
     if(c===0||!a[i-1]){path.moveTo(c,r);path.lineTo(c,r+1);}
     if(c===N-1||!a[i+1]){path.moveTo(c+1,r);path.lineTo(c+1,r+1);}
   }return path;
 }
 function fillLayer(ctx,get){
  const image=ctx.createImageData(N,N),b=image.data;
  for(let i=0;i<state.length;i++){const color=get(i);if(color){b[4*i]=color[0];b[4*i+1]=color[1];b[4*i+2]=color[2];b[4*i+3]=255;}}
  ctx.putImageData(image,0,0);
 }
 function holeLabels(mask){
   let labels=new Int32Array(mask.length), queue=new Int32Array(mask.length), serial=0;
   function flood(start,id){ if(mask[start]||labels[start])return;let head=0,tail=0;labels[start]=id;queue[tail++]=start;
    while(head<tail){const p=queue[head++],r=Math.floor(p/N),c=p%N;
     for(let dr=-1;dr<=1;dr++)for(let dc=-1;dc<=1;dc++){
      if(!dr&&!dc||r+dr<0||r+dr>=N||c+dc<0||c+dc>=N)continue;
      const i=p+dr*N+dc;if(!mask[i]&&!labels[i]){labels[i]=id;queue[tail++]=i;}
     }
    }
   }
   for(let j=0;j<N;j++){flood(j,-1);flood((N-1)*N+j,-1);flood(j*N,-1);flood(j*N+N-1,-1);}
   for(let i=0;i<mask.length;i++) if(!mask[i]&&!labels[i])flood(i,++serial);
   return [labels,serial];
 }
 const round=n=>n.toLocaleString("zh-CN",{minimumFractionDigits:2,maximumFractionDigits:2});
 const opacity=()=>$("opacity").value/100;
 function iou(mask){
   let inter=0, union=0;const [left,top,right,bottom]=data.box;
   for(let r=top;r<bottom;r++)for(let c=left;c<right;c++){const i=r*N+c;if(mask[i]||dirTruth[i])union++;if(mask[i]&&dirTruth[i])inter++;}
   return union?(100*inter/union).toFixed(2)+"%":"不适用";
 }
 const baseHoles=holeLabels(original)[1],baseArea=original.reduce((a,b)=>a+b,0),baseIou=iou(original);
 fillLayer(historyLayer,i=>old[i]?[56,186,255]:null);
 function refresh(){
  [holes,holeCount]=holeLabels(state);outlines=pixelPath(state);
  changed=state.some((v,i)=>v!==initial[i]);
  fillLayer(reviewLayer,i=>state[i]?(changed&&!initial[i]?[194,130,255]:(data.add?[32,226,164]:[255,85,72])):changed&&initial[i]?[66,220,251]:null);
  const area=state.reduce((a,b)=>a+b,0),d=(area-baseArea)*.04;
  $("summary").textContent=(data.manual?"原人工补绘":"原始预测")+" "+round(baseArea*.04)+" m² / "+baseHoles+" 孔　→　当前"+(changed?"预览":"轮廓")+" "+round(area*.04)+" m² / "+holeCount+" 孔（"+(d>0?"+":"")+round(d)+" m²）"+($("reference").checked?"　定位框同方向变化 IoU "+baseIou+" → "+iou(state):"");
  $("apply").disabled=!changed||!area; $("undo").disabled=!undo.length; $("redo").disabled=!redo.length;
  draw();
 }
 function draw(){
  const span=N/z;x=Math.max(0,Math.min(N-span,x));y=Math.max(0,Math.min(N-span,y));$("zoom").textContent=z.toFixed(2)+"×";
  canvases.forEach((canvas,j)=>{
   const ctx=canvas.getContext("2d"),w=canvas.width,scale=w/span, show=a=>ctx.drawImage(a,x,y,span,span,0,0,w,w);
   show(photos[j===0?0:1]);ctx.globalAlpha=opacity();if(j===0)show(historyLayer.canvas);if(j===2)show(reviewLayer.canvas);ctx.globalAlpha=1;
   if($("outline").checked){
    ctx.save();ctx.translate(-x*scale,-y*scale);ctx.scale(scale,scale);ctx.strokeStyle="#ffe066";ctx.lineWidth=2.2/scale;
    if(j<2)ctx.setLineDash([6/scale,4/scale]); ctx.stroke(outlines);ctx.restore();
   }
   if(j===2&&$("tool").value==="vertices"&&rings){
    ctx.fillStyle="#fff689";
    for(const poly of rings)for(const ring of poly)for(const [a,b] of ring){if(a>=x&&a<=x+span&&b>=y&&b<=y+span){ctx.beginPath();ctx.arc((a-x)*scale,(b-y)*scale,2.4,0,Math.PI*2);ctx.fill();}}
   }
   if(cursor&&!drag?.brush){const [a,b]=[(cursor[0]-x)*scale,(cursor[1]-y)*scale];ctx.beginPath();ctx.moveTo(a,0);ctx.lineTo(a,w);ctx.moveTo(0,b);ctx.lineTo(w,b);ctx.strokeStyle="#102729bf";ctx.lineWidth=3.5;ctx.stroke();ctx.strokeStyle="#fff";ctx.lineWidth=1.6;ctx.stroke();}
  });
  if(!cursor){$("one").disabled=true;$("position").textContent="移动光标，同步查看各图对应像素";return;}
  const col=Math.floor(cursor[0]),row=Math.floor(cursor[1]),i=row*N+col;
  $("one").disabled=holes[i]<1;
  const location=state[i]?"位于 "+data.code+" 候选内":holes[i]>0?"位于 "+data.code+" 内部空洞":"位于外轮廓之外";
  let info=(locked?"已锁定 · ":"")+"第 "+row+" 行、第 "+col+" 列（从 0 开始） · "+location+" · 2012 "+(old[i]?"有建筑":"无建筑")+" · 模型"+(model[i]?"报出变化":"未报出变化");
  if($("reference").checked)info+=" · 2016 "+(reference[i]?"有建筑":"无建筑")+" · 官方"+(truth[i]?"有变化":"无变化")+(truth[i]&&!model[i]?" · 疑似漏检":model[i]&&!truth[i]?" · 疑似误报":"");
  $("position").textContent=info;
 }
 function goto(a,b){cursor=[a,b];locked=true;x=a-N/z/2;y=b-N/z/2;draw();}
 function reset(full=false){const [l,t,r,b]=data.box;x=full?0:l;y=full?0:t;z=full?1:N/Math.max(r-l,b-t);locked=false;cursor=null;draw();}
 function zoom(by){const [a,b]=cursor||[x+N/z/2,y+N/z/2];z=Math.min(32,Math.max(1,z*by));x=a-N/z/2;y=b-N/z/2;draw();}
 const snapshot=()=>({mask:state.slice(),rings:rings&&clone(rings),ops:[...ops]});
 function restore(v){state=v.mask;rings=v.rings;ops=v.ops;$("notice").textContent="";refresh();}
 function saveAction(before,op){
  if(!state.some((v,i)=>before.mask[i]!==v)){restore(before);$("notice").textContent="未改变允许编辑的像素。";return;}
  if(!rings)rings=traceRings(state);
  undo.push(before);if(undo.length>24)undo.shift();redo=[];ops.push(op);$("notice").textContent="预览中，尚未修改地图。紫色为本次补入，青色为本次去除。";refresh();
 }
 function fill(single,i){
  const id=holes[i];if(single&&id<1){$("notice").textContent="请在右图点选一个内部孔洞。";return;}
  if(!holeCount){$("notice").textContent="没有可填的孔洞。";return;}
  const before=snapshot();for(let j=0;j<state.length;j++)if(allowed[j]&&holes[j]>0&&(!single||holes[j]===id))state[j]=1;
  rings=null;saveAction(before,single?"填补选中孔洞":"填补全部孔洞");
 }
 function brush(p,value){
  const j=Math.round(+$("brush").value),i=Math.floor(p[0]),k=Math.floor(p[1]);for(let r=Math.max(0,k-j);r<=Math.min(N-1,k+j);r++)for(let c=Math.max(0,i-j);c<=Math.min(N-1,i+j);c++){
    const q=r*N+c;if((r-k)**2+(c-i)**2<=j*j&&allowed[q])state[q]=value;
  }
 }
 function traceRings(mask){
   // Directed pixel edges keep foreground on the right. At diagonal junctions
   // turn right first so distinct four-connected outlines do not cross.
   const width=N+1, verts=new Map(), step=[1,width,-1,-width];
   const edge=(start,d)=>verts.set(start,(verts.get(start)||0)|(1<<d));
   for(let r=0;r<N;r++)for(let c=0;c<N;c++){
     const i=r*N+c;if(!mask[i])continue;
     const v=r*width+c;
     if(r===0||!mask[i-N])edge(v,0);
     if(c===N-1||!mask[i+1])edge(v+1,1);
     if(r===N-1||!mask[i+N])edge(v+width+1,2);
     if(c===0||!mask[i-1])edge(v+width,3);
   }
   const result=[];
   while(verts.size){
     const first=verts.keys().next().value;
     let v=first,d=[0,1,2,3].find(k=>verts.get(v)&(1<<k)), previous=-1, ring=[];
     do{
       if(d!==previous)ring.push([v%width,Math.floor(v/width)]);
       const remaining=verts.get(v)&~(1<<d);if(remaining)verts.set(v,remaining);else verts.delete(v);
       v+=step[d];previous=d;
       d=[(d+1)%4,d,(d+3)%4,(d+2)%4].find(k=>(verts.get(v)||0)&(1<<k));
     }while(v!==first&&d!==undefined);
     if(ring.length>=3&&v===first){
       const a=ring[0], b=ring[1], c=ring.at(-1);
       if((a[0]===b[0]&&a[0]===c[0])||(a[1]===b[1]&&a[1]===c[1]))ring.shift();
       result.push(ring);
     }
   }
   return [result];
 }
 function renderRings(next){
   const ctx=layer(); const path=new Path2D();
   for(const poly of next)for(const ring of poly){if(ring.length<3)continue;path.moveTo(...ring[0]);for(const p of ring.slice(1))path.lineTo(...p);path.closePath();}
   ctx.fill(path,"evenodd");const a=ctx.getImageData(0,0,N,N).data;
   return Uint8Array.from({length:N*N},(_,i)=>allowed[i]&&a[i*4+3]>127?1:0);
 }
 function changeRings(next, before, op){
   const oldRaster=renderRings(before.rings), nu=renderRings(next);
   state=before.mask.slice();for(let i=0;i<nu.length;i++)if(nu[i]!==oldRaster[i])state[i]=nu[i];
   rings=next;saveAction(before,op);
 }
 function nearest(p,segments=false){
   let best=null, dist=Infinity;
   rings?.forEach((poly,pi)=>poly.forEach((ring,ri)=>ring.forEach((pt,i)=>{
    const nx=ring[(i+1)%ring.length],dx=nx[0]-pt[0],dy=nx[1]-pt[1];
    const t=segments?Math.max(0,Math.min(1,((p[0]-pt[0])*dx+(p[1]-pt[1])*dy)/(dx*dx+dy*dy||1))):0;
    const d=Math.hypot(p[0]-pt[0]-t*dx,p[1]-pt[1]-t*dy);
    if(d<dist){dist=d;best={pi,ri,i,px:pt[0]+t*dx,py:pt[1]+t*dy};}
   })));return dist<=14*N/z/canvases[2].clientWidth?best:null;
 }
 function edgeEdit(p, orthogonal){
   const e=nearest(p,true);if(!e){$("notice").textContent="请在右图点击要调整的边。";return;}
   const before=snapshot(),next=clone(rings),ring=next[e.pi][e.ri], a=ring[e.i],b=ring[(e.i+1)%ring.length],prev=ring[(e.i+ring.length-1)%ring.length],after=ring[(e.i+2)%ring.length];
   if(orthogonal){const axis=Math.abs(b[0]-a[0])>=Math.abs(b[1]-a[1])?1:0, v=Math.round((a[axis]+b[axis])/2);a[axis]=b[axis]=v;}
   else{
     // Straighten local jagged edge by dropping two intermediate vertices of a four-vertex segment.
     if(ring.length<5){$("notice").textContent="当前边界已很简单，不能再减少顶点。";return;}
     const axis=Math.abs(after[0]-prev[0])>=Math.abs(after[1]-prev[1])?0:1;
     const step=after[axis]-prev[axis];
     if(Math.abs(step)<1 || [a,b].some(q=>(q[axis]-prev[axis])*step<0||(after[axis]-q[axis])*step<0)){ $("notice").textContent="所选边靠近角点，请换一段边。";return;}
     const drop=new Set([e.i,(e.i+1)%ring.length]);next[e.pi][e.ri]=ring.filter((_,k)=>!drop.has(k));
   }
   changeRings(next,before,orthogonal?"边界直角化（水平／垂直对齐）":"局部边线拉直");
 }
 function snap(p){return p.map(n=>Math.max(0,Math.min(N,Math.round(n))));}
 for(const [j,c] of canvases.entries()){
  const position=e=>{const r=c.getBoundingClientRect();return [Math.max(0,Math.min(N-.001,x+(e.clientX-r.left)*N/z/r.width)),Math.max(0,Math.min(N-.001,y+(e.clientY-r.top)*N/z/r.height))];};
  listen(c,"pointerdown",e=>{
    if(e.button!==0)return;
    const p=position(e),tool=j===2?$("tool").value:"browse", i=Math.floor(p[1])*N+Math.floor(p[0]);
    if(tool==="fill"){cursor=p;locked=true;fill(true,i);return;}
    if(tool==="straighten"||tool==="square"){edgeEdit(p,tool==="square");return;}
    if(tool==="vertices"){
      const v=nearest(p),edge=nearest(p,true);
      if(!v&&!edge){$("notice").textContent="请点轮廓边插点或拖动顶点。";return;}
      const before=snapshot(),next=clone(rings);
      if(e.shiftKey&&v){const ring=next[v.pi][v.ri];if(ring.length>3){ring.splice(v.i,1);changeRings(next,before,"删除顶点");}return;}
      if(!v&&edge){next[edge.pi][edge.ri].splice(edge.i+1,0,[edge.px,edge.py]);rings=next;draw();return;}
      drag={vertex:v,before,next};c.setPointerCapture(e.pointerId);return;
    }
    if(tool==="paint"||tool==="erase"){
      drag={brush:true,before:snapshot(),last:p,value:tool==="paint"?1:0};cursor=p;brush(p,drag.value);c.setPointerCapture(e.pointerId);return;
    }
    drag={pan:true,sx:e.clientX,sy:e.clientY,x,y};c.setPointerCapture(e.pointerId);
  });
  listen(c,"pointermove",e=>{
    const p=position(e);
    if(drag?.pan){x=drag.x+(drag.sx-e.clientX)*N/z/c.clientWidth;y=drag.y+(drag.sy-e.clientY)*N/z/c.clientWidth;}
    else if(drag?.brush){const [lx,ly]=drag.last,steps=Math.max(1,Math.ceil(Math.hypot(p[0]-lx,p[1]-ly)/Math.max(1,+$("brush").value*.5)));
      for(let k=1;k<=steps;k++)brush([lx+(p[0]-lx)*k/steps,ly+(p[1]-ly)*k/steps],drag.value);drag.last=p;
      fillLayer(reviewLayer,i=>state[i]?[195,136,250]:null);
    }else if(drag?.vertex){const v=drag.vertex;drag.next[v.pi][v.ri][v.i]=snap(p);rings=drag.next;}
    else if(!locked)cursor=p;
    draw();
  });
  listen(c,"pointerup",e=>{
    if(!drag)return;
    const d=drag;drag=null;
    if(d.pan&&Math.hypot(e.clientX-d.sx,e.clientY-d.sy)<4){cursor=position(e);locked=!locked;draw();}
    if(d.brush){rings=null;saveAction(d.before,d.value?"画笔补漏":"橡皮擦");}
    if(d.vertex)changeRings(d.next,d.before,"拖动顶点");
  });
  listen(c,"pointercancel",()=>{const d=drag;drag=null;if(d?.before)restore(d.before);});
  listen(c,"pointerleave",()=>{if(!locked&&!drag){cursor=null;draw();}});
  listen(c,"dblclick",e=>{if(j<2||$("tool").value==="browse"){cursor=position(e);locked=true;zoom(2);}});
 }
 listen($("tool"),"change",()=>{
  if($("tool").value==="vertices")$("notice").textContent="拖动顶点；点边增加顶点；Shift＋单击删除。";
  draw();
 });
 listen($("undo"),"click",()=>{if(undo.length){redo.push(snapshot());restore(undo.pop());}});
 listen($("redo"),"click",()=>{if(redo.length){undo.push(snapshot());restore(redo.pop());}});
 listen($("one"),"click",()=>{if(cursor)fill(true,Math.floor(cursor[1])*N+Math.floor(cursor[0]));});
 listen($("all"),"click",()=>fill(false,0));
 listen($("reset"),"click",()=>reset());listen($("extent"),"click",()=>reset(true));
 listen($("plus"),"click",()=>zoom(2));listen($("minus"),"click",()=>zoom(.5));
 listen($("outline"),"change",draw);listen($("opacity"),"input",draw);listen($("reference"),"change",refresh);
 listen($("locate"),"click",()=>{const c=+$("col").value,r=+$("row").value;if(c>=0&&c<N&&r>=0&&r<N)goto(c+.5,r+.5);});
 listen($("full"),"click",()=>document.fullscreenElement?document.exitFullscreen():$("review-root").requestFullscreen());
 listen($("apply"),"click",()=>{
   const runs=[];
   for(let r=0;r<N;r++)for(let c=0;c<N;){
     const i=r*N+c;if(initial[i]===state[i]){++c;continue;}
     const s=c,v=state[i];while(c<N&&initial[r*N+c]!==state[r*N+c]&&state[r*N+c]===v)c++;
     runs.push([r,s,c,v]);
   }
   if(!runs.length || runs.length>100000){$("notice").textContent="没有修改或范围过大。";return;}
   $("apply").disabled=true;
   setTriggerValue("commit",{runs,ops});
 });
 reset();refresh();
 })().catch(()=>{$("notice").textContent="影像加载失败，请重新选择候选。";});
 return ()=>{stopped=true;ctrl.abort();};
}
