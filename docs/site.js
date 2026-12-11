const film = document.querySelector('video');
if (!matchMedia('(prefers-reduced-motion: reduce)').matches && !navigator.connection?.saveData) {
  film.play().catch(()=>{ /* Native controls remain available. */ });
}
const cases = [
  [
    "2D / 1",
    83.21,
    2.29,
    36.3,
    37
  ],
  [
    "2D / 2",
    86.1,
    6.29,
    13.7,
    530
  ],
  [
    "2D / 3",
    78.19,
    2.24,
    34.92,
    44
  ],
  [
    "3D / 1",
    120.53,
    4.4,
    27.39,
    40
  ],
  [
    "3D / 2",
    123.5,
    11.92,
    10.36,
    979
  ],
  [
    "3D / 3",
    113.82,
    4.34,
    26.22,
    26
  ],
  [
    "Synthetic cube",
    2914.03,
    189.54,
    15.37,
    1140
  ],
  [
    "L1448",
    1581.94,
    101.16,
    15.64,
    139
  ]
];
const el = id=>document.getElementById(id);
const group = document.querySelector('.cases');
function show(i){
  const [,old,time,ratio,n]=cases[i];
  [...group.children].forEach((btn,j)=>btn.setAttribute('aria-pressed',i===j));
  el('speed').textContent=ratio+'×';
  el('note').textContent='speedup · '+n+' structures';
  el('label').textContent=i===6?'Python + sparse index':'astrodendro 0.3.1';
  el('old').textContent=old.toFixed(2)+' ms';
  el('new').textContent=time.toFixed(2)+' ms';
  el('fast').style.width=(100*time/old)+'%';
  el('params').textContent=i===7?'53 × 105 × 105 · minimum 1 · delta 0.3 · 20 pixels':i===6?'80 × 96 × 96 · minimum 0.5 · delta 1 · 20 pixels':
    (i<3?'400 × 400 · minimum 2.5':'51 × 51 × 51 · minimum 4.5')+
    [' · 20 pixels',' · no extra pruning',' · delta 1'][i%3];
}
cases.forEach(([name],i)=>{
  const btn=document.createElement('button');
  btn.textContent=name;
  btn.onclick=()=>show(i);
  group.append(btn);
});
show(7);
