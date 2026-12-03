async function engine(bytes){
 const {instance}=await WebAssembly.instantiate(bytes);
 const rt=instance.exports;
 let width=0;
 return {
 load(data){
   if(data.length>150000)throw Error("Model exceeds runtime capacity");
   new Uint8Array(rt.memory.buffer,rt.model_buffer(),data.length).set(data);
   if(rt.load(data.length)!==0)throw Error("Incompatible model or failed integrity check");
   width=data[8]+256*data[9];
 },
 reset:()=>{rt.reset();rt.memory_reset()},
 step(obs,mode=0){
   new Float32Array(rt.memory.buffer,rt.observation(),55).set(obs);
   if(mode)rt.memory_observe(rt.observation(),mode===2?1:0);
   return rt.step();
 },
 hidden:()=>new Float32Array(rt.memory.buffer,rt.hidden(),width),
 memoryBytes:rt.memory.buffer.byteLength
 };
}
