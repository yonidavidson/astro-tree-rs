const film=document.querySelector("video");
const cinema=document.getElementById("cinema");
const watch=document.getElementById("watch");
watch.addEventListener("click", event=>{
  if (!cinema.showModal) return;
  event.preventDefault();
  cinema.showModal();
  film.muted=false;
  film.play().catch(()=>film.focus());
});
document.getElementById("close").onclick=()=>cinema.close();
cinema.addEventListener("click",e=>{if(e.target===cinema) cinema.close();});
cinema.addEventListener("close",()=>{
  film.pause();
  film.currentTime=0;
  watch.focus({preventScroll:true});
});
const cases = [
  ["2D / 1", 77.5, 1.18, 65.89, 37],
  ["2D / 2", 79.38, 5.72, 13.88, 530],
  ["2D / 3", 75.53, 1.18, 64.15, 44],
  ["3D / 1", 108.7, 1.6, 67.96, 40],
  ["3D / 2", 113.45, 10.04, 11.3, 979],
  ["3D / 3", 107.46, 1.39, 77.04, 26],
  ["Synthetic cube", 2579.88, 49.28, 52.35, 1140],
  ["L1448", 1373.85, 23.45, 58.58, 139],
  ["Herschel", 1932.31, 31.86, 60.65, 648],
  ["HI4PI", 9365.95, 117.59, 79.65, 431],
  ["Full workflow", 10743.82, 362.24, 29.66, 431],
  ["Hubble XDF", 55414.39, 225.24, 246.02, 3053],
  ["Separate regions", 528.87, 223.12, 2.37, 4],
  ["Connected HI4PI", 86.81, 81.89, 1.06, 431],
  ["Hubble GOODS-N", 13088.01, 10167.50, 1.29, 64301]
];
const el = id=>document.getElementById(id);

const picker=el('case-picker');
picker.onchange=()=>show(Number(picker.value));
function format(t){return t>=1000?(t/1000).toFixed(2)+' s':t.toFixed(2)+' ms'}
function show(i){
  picker.value=String(i);
  const [,old,time,ratio,n]=cases[i];
  el('speed').textContent=ratio+'×';
  el('note').textContent='speedup · '+n+' structures';
  el('candidate').textContent=i===14?'v0.8 · 4 workers':i>=12?'v0.6 · 4 workers':'astro-tree-rs';
  el('label').textContent=i===14?'v0.7 · 4 workers':i>=12?'v0.6 · 1 worker':i===6?'Python + sparse index':'astrodendro 0.3.1';
  el('old').textContent=format(old);
  el('new').textContent=format(time);
  el('fast').style.width=(100*time/old)+'%';
  el('params').textContent=i===14?'GOODS-N · 419 million pixels · 37 regions · median of 3 builds':i===13?'HI4PI · connected across candidate cuts · one growth partition':
    i===12?'Synthetic 128³ cube · four separated regions · construction only':
    i===11?'F435W · 10,500 × 10,500 · construction only · one run':i===10?'HI4PI · 10.1 million voxels · FITS to catalog and HDF5 · 4 workers':
    i===9?'450 × 150 × 150 · minimum 1 K · delta 0.5 · 20 pixels':
    i===8?'1530 × 1719 · minimum 3 MJy/sr · delta 0.5 · 20 pixels':
    i===7?'53 × 105 × 105 · minimum 1 · delta 0.3 · 20 pixels':i===6?'80 × 96 × 96 · minimum 0.5 · delta 1 · 20 pixels':
    (i<3?'400 × 400 · minimum 2.5':'51 × 51 × 51 · minimum 4.5')+
    [' · 20 pixels',' · no extra pruning',' · delta 1'][i%3];
}
for(const i of [10,14,11,9,8,7,12,13,6,0,1,2,3,4,5]) picker.add(new Option(cases[i][0], i));
show(10);

const shells = ['Linux / macOS', 'Windows PowerShell'];
shells.forEach((label, i)=>{
  const button=document.createElement('button');
  button.textContent=label;
  button.onclick=()=>{
    for (const b of el('platforms').children) b.setAttribute('aria-pressed',b===button);
    const activate=i===1?'.venv\\Scripts\\Activate.ps1':'. .venv/bin/activate';
    el('install').textContent=`python -m venv .venv
${activate}
python -m pip install astro-tree-rs
astro-tree --help`;
  };
  el('platforms').append(button);
});
el('platforms').firstElementChild.click();

for (const block of document.querySelectorAll('pre')) {
  const button = document.createElement('button');
  button.className='copy';
  button.textContent='Copy code';
  button.setAttribute('aria-live','polite');
  button.onclick=async()=>{
    const code=block.querySelector('code');
    try {
      await navigator.clipboard.writeText(code.textContent);
      button.textContent='Copied';
    } catch {
      const selection=window.getSelection();
      selection.selectAllChildren(code);
      button.textContent='Selected';
    }
    setTimeout(()=>button.textContent='Copy code',1800);
  };
  block.prepend(button);
}