export default function({parentElement:root,data,setTriggerValue}){
 const c=root.querySelector('canvas'),ctx=c.getContext('2d'),im=new Image();
 let points=data.points.slice(),back=[],ahead=[],move=-1;
 const factor=()=>c.width/c.clientWidth,dist=(a,b)=>Math.hypot(a[0]-b[0],a[1]-b[1]);
 const pos=e=>{let r=c.getBoundingClientRect();return [Math.max(0,Math.min(c.width,(e.clientX-r.left)*factor())),Math.max(0,Math.min(c.height,(e.clientY-r.top)*factor()))]};
 function render(){
  ctx.drawImage(im,0,0);ctx.lineWidth=2*factor();ctx.strokeStyle='#ffdc45';ctx.fillStyle='#ffcc4440';ctx.beginPath();
  points.forEach(([x,y])=>ctx.lineTo(x,y));if(!data.line){ctx.closePath();ctx.fill()}ctx.stroke();
  for(let [x,y] of points){ctx.beginPath();ctx.arc(x,y,4*factor(),0,Math.PI*2);ctx.fillStyle='#13262f';ctx.fill();ctx.stroke()}
  let a=points.reduce((s,[x,y],i)=>{let b=points[(i+1)%points.length];return s+x*b[1]-y*b[0]},0);
  root.querySelector('output').textContent=points.length+' 个顶点'+(data.line?'':' · 轮廓面积 '+(Math.abs(a)*.02).toFixed(2)+' ㎡');
 }
 function snapshot(){back.push(points.slice());ahead=[]}
 c.width=data.size;c.height=data.size;im.onload=render;im.src=data.photo;
 c.onpointerdown=e=>{
  let p=pos(e),i=points.findIndex(q=>dist(p,q)<7*factor());snapshot();
  if(i>=0&&e.shiftKey){points.splice(i,1);render();return}
  if(i<0){i=points.length;
   if(!data.line&&points.length>=3){
    for(let j=0;j<points.length;j++){
     let a=points[j],b=points[(j+1)%points.length],dx=b[0]-a[0],dy=b[1]-a[1];
     let t=Math.max(0,Math.min(1,((p[0]-a[0])*dx+(p[1]-a[1])*dy)/(dx*dx+dy*dy)));
     if(dist(p,[a[0]+t*dx,a[1]+t*dy])<6*factor()){i=j+1;break}
    }
   }
   points.splice(i,0,p)
  }
  move=i;c.setPointerCapture(e.pointerId);render()
 };
 c.onpointermove=e=>{if(move>=0){points[move]=pos(e);render()}};
 c.onpointerup=c.onpointercancel=()=>{move=-1};
 root.querySelector('#undo').onclick=()=>{if(back.length){ahead.push(points);points=back.pop();render()}};
 root.querySelector('#redo').onclick=()=>{if(ahead.length){back.push(points);points=ahead.pop();render()}};
 root.querySelector('#clear').onclick=()=>{snapshot();points=[];render()};
 root.querySelector('#apply').onclick=()=>{if(points.length>=(data.line?2:3))setTriggerValue('shape',points)};
}
