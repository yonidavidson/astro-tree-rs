// IDs change with pruning. Track a peak by its original cube coordinate.
const byId = id => document.getElementById(id);
const canvas = byId('sky-map'), ctx = canvas.getContext('2d');
const cutoff = byId('cutoff'), extent = byId('extent'), region = byId('region');
const reset = byId('reset-cloud'), timing = byId('timing');
const width = 105, plane = width*width, pixels = 6;
const background = document.createElement('canvas');
background.width = background.height = width;
const bg = background.getContext('2d');
const palette = [[4,8,23],[19,70,121],[72,202,237],[255,242,201],[255,150,59]];
const group=byId('group');
let parents;
let wasm, intensity, peaks, labels, selected = 260968;
const xy = pos => [(pos%width+.5)*pixels,(width-.5-Math.floor(pos/width)%width)*pixels];
function draw() {
  const leaf = peaks.find(p=>p.pos===selected) || peaks[0];
  const sibling = leaf && leaf.parent>=0 && peaks.find(p=>p!==leaf && p.parent===leaf.parent);
  const connected=group.getAttribute('aria-pressed')==='true';
  function root(i){while(parents[i]>=0)i=parents[i];return i}
  const focus=leaf && root(leaf.id);
  const marked=parents.map((_,i)=>connected ? root(i)===focus : i===leaf?.id);
  const mask = new Uint8Array(plane);
  for(let i=0;i<labels.length;i++){
    if(labels[i]<0) continue;
    const k=i%plane;
    mask[k]=marked[labels[i]] ? 2 : Math.max(mask[k],1);
  }
  const picture=bg.createImageData(width,width);
  for(let i=0;i<plane;i++){
    const v=Math.max(0,Math.min(3.999,(intensity[i]-32)/50));
    const a=Math.floor(v), off=((104-Math.floor(i/width))*width+i%width)*4;
    for(let c=0;c<3;c++){
      const shade=palette[a][c]*(1-v+a)+palette[a+1][c]*(v-a);
      picture.data[off+c]=mask[i]===2?[255,167,74][c]:shade*(mask[i]?1:.38);
    }
    picture.data[off+3]=255;
  }
  bg.putImageData(picture,0,0);
  ctx.drawImage(background,0,0,630,630);
  if(!leaf){byId('measures').textContent='Lower the cutoff or the minimum size.';return;}
  selected=leaf.pos;
  region.value=String(selected);
  if(sibling){
    ctx.beginPath();ctx.moveTo(...xy(selected));ctx.lineTo(...xy(sibling.pos));
    ctx.setLineDash([5,4]);ctx.strokeStyle='#fff';ctx.lineWidth=2;ctx.stroke();ctx.setLineDash([]);
  }
  for(const p of [...peaks,leaf]){
    ctx.beginPath();ctx.arc(...xy(p.pos),p===leaf?15:p===sibling?10:5,0,2*Math.PI);
    ctx.lineWidth=p===leaf?7:3;ctx.strokeStyle='#051021';ctx.stroke();
    ctx.lineWidth=p===leaf?4:1.5;ctx.strokeStyle=marked[p.id]?'#ffc278':'#e4f9ff';ctx.stroke();
  }
  let info='Peak brightness <b>'+leaf.peak.toFixed(2)+'</b> · Velocity <b>'+leaf.v.toFixed(2)+' km/s</b><br>';
  if(sibling) info+='Shares a branch with peak '+sibling.id+'. Their velocities differ by <b>'+Math.round(Math.abs(leaf.v-sibling.v)*1000)+' m/s</b>.';
  else info+=leaf.parent<0?'This peak stands alone at this cutoff.':'This peak joins a larger branch.';
  if(connected)info+='<br><b>'+peaks.filter(p=>marked[p.id]).length+'</b> peaks in this connected tree.';
  byId('measures').innerHTML=info;
}
function build(){
  byId('cut-val').textContent=(+cutoff.value).toFixed(2);
  byId('size-val').textContent=extent.value+' voxels';
  const start=performance.now(), n=wasm.run(+cutoff.value,+extent.value);
  timing.textContent='Rust · '+(performance.now()-start).toFixed(1)+' ms';
  labels=new Int32Array(wasm.memory.buffer,wasm.labels(),plane*53);
  const rows=new Float64Array(wasm.memory.buffer,wasm.table(),6*n);
  peaks=[];parents=[];
  for(let i=0;i<n;i++){
    const [pos,peak,,parent,isLeaf,v]=rows.subarray(i*6,i*6+6);
    parents.push(parent);
    if(isLeaf) peaks.push({id:i,pos,peak,parent,v});
  }
  peaks.sort((a,b)=>b.peak-a.peak);
  byId('peak-count').textContent=peaks.length;
  region.replaceChildren(...peaks.map(p=>new Option('Peak '+p.id+'   ·   '+p.v.toFixed(2)+' km/s',p.pos)));
  region.disabled=!peaks.length;
  draw();
}
function load(path){
  return fetch(path).then(r=>{if(!r.ok)throw Error(path);return r.arrayBuffer()});
}
async function init(){
  try{
    const [code,map]=await Promise.all([load('tree.wasm'),load('l1448.map')]);
    wasm=(await WebAssembly.instantiate(code)).instance.exports;
    intensity=new Uint8Array(map);
    cutoff.disabled=extent.disabled=reset.disabled=false;
    cutoff.oninput=extent.oninput=build;
    function setGroup(on){
      group.setAttribute('aria-pressed',String(on));
      group.textContent=on?'Show selected peak':'Show connected gas';
    }
    group.disabled=false;
    group.onclick=()=>{setGroup(group.getAttribute('aria-pressed')!=='true');draw()};
    reset.onclick=()=>{setGroup(false);selected=260968;cutoff.value='1';extent.value='20';build()};
    region.onchange=()=>{selected=+region.value;draw()};
    canvas.onclick=e=>{
      const box=canvas.getBoundingClientRect();
      const x=(e.clientX-box.left)*630/box.width,y=(e.clientY-box.top)*630/box.height;
      let best=Infinity;
      for(const p of peaks){
        const [u,v]=xy(p.pos), d=(u-x)**2+(v-y)**2;
        if(d<best){best=d;selected=p.pos}
      }
      draw();
    };
    build();
  }catch(error){timing.textContent='Map unavailable. Reload to retry.';console.error(error)}
}
init();
