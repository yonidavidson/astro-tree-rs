const film = document.querySelector('video');
const watch = document.getElementById('watch');
if (watch) {
  const preview = () => { film.controls = false; watch.hidden = false; };
  watch.addEventListener('click', async () => {
    film.muted = false;
    if (film.ended) film.currentTime = 0;
    try { await film.play(); film.focus(); }
    catch { film.controls = true; watch.hidden = true; }
  });
  film.addEventListener('play', () => { watch.hidden = true; film.controls = true; });
  film.addEventListener('ended', preview);
  preview();
}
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
  ["Full workflow", 10503.65, 425.91, 24.66, 431],
  ["Hubble XDF", 55414.39, 225.24, 246.02, 3053],
  ["Separate regions", 528.87, 223.12, 2.37, 4],
  ["Connected HI4PI", 86.81, 81.89, 1.06, 431]
];
const el = id=>document.getElementById(id);
const group = document.querySelector('.cases');
const picker=el('case-picker');
picker.onchange=()=>show(Number(picker.value));
function show(i){
  picker.value=String(i);
  const [,old,time,ratio,n]=cases[i];
  [...group.children].forEach((btn,j)=>btn.setAttribute('aria-pressed',i===Number(btn.dataset.index)));
  el('speed').textContent=ratio+'×';
  el('note').textContent='speedup · '+n+' structures';
  el('candidate').textContent=i>=12?'v0.6 · 4 workers':'astro-tree-rs';
  el('label').textContent=i>=12?'v0.6 · 1 worker':i===6?'Python + sparse index':'astrodendro 0.3.1';
  el('old').textContent=old.toFixed(2)+' ms';
  el('new').textContent=time.toFixed(2)+' ms';
  el('fast').style.width=(100*time/old)+'%';
  el('params').textContent=i===13?'HI4PI · connected across candidate cuts · one growth partition':
    i===12?'Synthetic 128³ cube · four separated regions · construction only':
    i===11?'F435W · 10,500 × 10,500 · construction only · one run':i===10?'HI4PI · FITS to centroid catalog and HDF5 tree':
    i===9?'450 × 150 × 150 · minimum 1 K · delta 0.5 · 20 pixels':
    i===8?'1530 × 1719 · minimum 3 MJy/sr · delta 0.5 · 20 pixels':
    i===7?'53 × 105 × 105 · minimum 1 · delta 0.3 · 20 pixels':i===6?'80 × 96 × 96 · minimum 0.5 · delta 1 · 20 pixels':
    (i<3?'400 × 400 · minimum 2.5':'51 × 51 × 51 · minimum 4.5')+
    [' · 20 pixels',' · no extra pruning',' · delta 1'][i%3];
}
cases.forEach(([name],i)=>{
  const btn=document.createElement('button');
  btn.textContent=name;
  btn.dataset.index=i;
  btn.onclick=()=>show(i);
  if (i>=7) group.prepend(btn); else group.append(btn);
});

for(const btn of group.children) picker.add(new Option(btn.textContent, btn.dataset.index));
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
