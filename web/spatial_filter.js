class SpatialFilter {
 constructor(){this.cells=new Int8Array(2*135*135);this.pos=67*135+67}
 observe(obs){
  const area=135*135,delta=[-135,135,-1,1],offset=Array.from({length:25},(_,i)=>((i/5|0)-2)*135+i%5-2);
  const action=obs.subarray(50,54).indexOf(1),clamp=(x,m)=>Math.min(m,Math.max(-m,x));
  if(action>=0){
   const moved=this.pos+delta[action];
   const score=p=>offset.reduce((s,d,i)=>s+clamp(this.cells[p+d],3)*(2*obs[i]-1),0);
   if(score(moved)-score(this.pos)>=clamp(this.cells[moved],5))this.pos=moved;
  }
  const out=obs.slice();
  for(let c=0;c<2;c++)for(let i=0;i<25;i++){
   const addr=c*area+this.pos+offset[i],j=c*25+i;
   this.cells[addr]=i===12?-12:clamp(this.cells[addr]+2*obs[j]-1,12);
   out[j]=Number(this.cells[addr]>0);
  }
  return out;
 }
}
