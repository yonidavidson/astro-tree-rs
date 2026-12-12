// Run with Node to check the compiled site asset independently of the DOM.
import { readFileSync } from 'node:fs';
import assert from 'node:assert/strict';
const engine = new WebAssembly.Instance(new WebAssembly.Module(readFileSync('docs/tree.wasm'))).exports;
for (const [cut, peaks] of [[1,73],[1.3,61],[1.6,47],[1,73]]) {
  const n=engine.run(cut,20);
  const table=new Float64Array(engine.memory.buffer,engine.table(),n*6);
  assert.equal(table.filter((x,i)=>i%6===4&&x===1).length,peaks);
  if(cut===1){
    assert.equal(table[84*6+3],55);
    assert.equal(table[121*6+3],55);
    assert.equal(Math.round(1000*(table[121*6+5]-table[84*6+5])),649);
  }
}
