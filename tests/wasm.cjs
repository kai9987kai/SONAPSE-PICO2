const fs=require('node:fs');
(async()=>{
 const {instance}=await WebAssembly.instantiate(fs.readFileSync(__dirname+'/../runtime/wasm/pico2.wasm'));
 const rt=instance.exports, data=fs.readFileSync(process.argv[2]);
 new Uint8Array(rt.memory.buffer,rt.model_buffer(),data.length).set(data);
 if(rt.load(data.length)!==0)throw Error("load failed");
 const result=JSON.parse(fs.readFileSync(0,'utf8')).map(obs=>{
   new Float32Array(rt.memory.buffer,rt.observation(),55).set(obs);
   rt.step();
   return Array.from(new Float32Array(rt.memory.buffer,rt.logits(),4));
 });
 console.log(JSON.stringify(result));
})();
