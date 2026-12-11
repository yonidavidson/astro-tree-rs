const film = document.querySelector('video');
if (!matchMedia('(prefers-reduced-motion: reduce)').matches && !navigator.connection?.saveData) {
  film.play().catch(()=>{ /* Native controls remain available. */ });
}
const cases = [
 ['2D / 1',87.54,2.37,36.99,37],['2D / 2',78.70,6.01,13.1,530],['2D / 3',75.78,2.54,29.78,44],
 ['3D / 1',106.16,4,26.54,40],['3D / 2',111.42,11.51,9.68,979],['3D / 3',108.05,3.92,27.58,26],
 ['Synthetic cube',2541.98,168.69,15.07,1140]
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
  el('params').textContent=i===6?'80 × 96 × 96 · minimum 0.5 · delta 1 · 20 pixels':
    (i<3?'400 × 400 · minimum 2.5':'51 × 51 × 51 · minimum 4.5')+
    [' · 20 pixels',' · no extra pruning',' · delta 1'][i%3];
}
cases.forEach(([name],i)=>{
  const btn=document.createElement('button');
  btn.textContent=name;
  btn.onclick=()=>show(i);
  group.append(btn);
});
show(6);
