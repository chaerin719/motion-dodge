// 내보낸 입력 구간과 수업 MLP 가중치만 사용한다. 파일명과 정답은 인자로 받지 않는다.
function unpack(text) {
  return new Float32Array(Uint8Array.from(atob(text), ch=>ch.charCodeAt(0)).buffer);
}
const weights={};
for(const method of ['base','both']) weights[method]=motion.models[method].map(unpack);
function linear(x, W, bias, relu) {
  const y=new Float32Array(bias.length);
  for(let j=0;j<y.length;j++){
    let value=bias[j], offset=j*x.length;
    for(let i=0;i<x.length;i++) value+=W[offset+i]*x[i];
    y[j]=relu ? Math.max(value,0) : value;
  }
  return y;
}
function predict(input,method) {
  const [w1,b1,w2,b2,w3,b3]=weights[method], data=unpack(input);
  const frames=motion.frames, width=102, step=frames*width;
  const avg=[0,0,0];
  if(data.length%step || !data.length) throw Error('구간 크기 확인 필요');
  for(let i=0;i<data.length;i+=step) {
    let x=data.subarray(i,i+step);
    if(method==='base'){
      // 수업 기본 모델은 프레임마다 앞쪽 99개 관절 좌표만 읽는다.
      const xyz=new Float32Array(99*frames);
      for(let j=0;j<frames;j++) xyz.set(x.subarray(j*width,j*width+99),j*99);
      x=xyz;
    }
    const h1=linear(x,w1,b1,true), h2=linear(h1,w2,b2,true);
    const z=linear(h2,w3,b3,false);
    const p=Array.from(z,v=>Math.exp(v-Math.max(...z)));
    const total=p.reduce((a,b)=>a+b);
    p.forEach((v,k)=>avg[k]+=v/total/(data.length/step));
  }
  const index=avg.indexOf(Math.max(...avg));
  return {probs:avg, action:motion.labels[index], confidence:avg[index]};
}
