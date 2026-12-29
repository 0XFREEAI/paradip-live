import * as ort from './runtime/ort.wasm.min.mjs'
ort.env.wasm.numThreads=1
ort.env.wasm.wasmPaths=new URL('./runtime/',import.meta.url).href
const source=new URL('../voice-model/odia-eee9033/',import.meta.url)
let session,vocab,allowed
async function model(){
 const res=await fetch(new URL('manifest.json',source));if(!res.ok)throw Error('Speech model unavailable')
 const {size,parts}=await res.json(),cache=await caches.open('paradip-odia-chunks-eee9033')
 let file,writer,bytes
 try{
  const dir=await navigator.storage.getDirectory();file=await dir.getFileHandle('odia-eee9033.onnx',{create:true})
  const existing=await file.getFile()
  if(existing.size===size)return new Uint8Array(await existing.arrayBuffer())
  writer=await file.createWritable()
 }catch{file=null}
 if(!writer)bytes=new Uint8Array(size)
 let next=0,done=0,offset=0
 for(const part of parts){part.offset=offset;offset+=part.size}
 async function download(){
  while(next<parts.length){
   const part=parts[next++],url=new URL(part.name,source)
   let ok=false
   for(let attempt=0;attempt<3&&!ok;attempt++){
    const saved=await cache.match(url),response=saved||await fetch(url,{signal:AbortSignal.timeout(60000)})
    if(!response.ok)continue
    const data=await response.arrayBuffer()
    const hash=Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256',data)),b=>b.toString(16).padStart(2,'0')).join('')
    if(hash!==part.sha256||data.byteLength!==part.size){await cache.delete(url);continue}
    if(writer)await writer.write({type:'write',position:part.offset,data});else bytes.set(new Uint8Array(data),part.offset);if(!saved&&!writer)await cache.put(url,new Response(data)).catch(()=>{})
    done+=part.size;postMessage({progress:Math.floor(done*100/size)});ok=true
   }
   if(!ok)throw Error('Speech model chunk unavailable')
  }
 }
 try{await Promise.all(Array.from({length:3},download));if(writer){await writer.close();return new Uint8Array(await (await file.getFile()).arrayBuffer())}return bytes}
 catch(e){await writer?.abort().catch(()=>{});throw e}
}
const N=512,rev=Array.from({length:N},(_,n)=>parseInt(n.toString(2).padStart(9,'0').split('').reverse().join(''),2))
const cos=Array.from({length:256},(_,k)=>Math.cos(-2*Math.PI*k/N)),sin=cos.map((_,k)=>Math.sin(-2*Math.PI*k/N))
const hann=Array.from({length:N},(_,n)=>n<56||n>=456?0:.5-.5*Math.cos(2*Math.PI*(n-56)/400))
const edge=Array.from({length:82},(_,i)=>{const mel=i*(15+27*Math.log(8)/Math.log(6.4))/81;return mel<15?mel*200/3:1000*6.4**((mel-15)/27)})
const bands=Array.from({length:80},(_,m)=>{const list=[];for(let k=0;k<=256;k++){const hz=k*31.25,w=Math.min((hz-edge[m])/(edge[m+1]-edge[m]),(edge[m+2]-hz)/(edge[m+2]-edge[m+1]));if(w>0)list.push([k,2*w/(edge[m+2]-edge[m])])}return list})
function features(samples){
 const T=1+Math.floor(samples.length/160),data=new Float32Array(80*T),r=new Float64Array(N),im=new Float64Array(N),power=new Float64Array(257)
 for(let t=0;t<T;t++){
  im.fill(0)
  for(let j=0;j<N;j++){const i=t*160+j-256;r[rev[j]]=i>=0&&i<samples.length?(samples[i]-.97*(samples[i-1]||0))*hann[j]:0}
  for(let width=2;width<=N;width*=2)for(let base=0;base<N;base+=width)for(let n=0;n<width/2;n++){
   const a=base+n,b=a+width/2,k=n*N/width,re=r[b]*cos[k]-im[b]*sin[k],ii=r[b]*sin[k]+im[b]*cos[k]
   r[b]=r[a]-re;im[b]=im[a]-ii;r[a]+=re;im[a]+=ii
  }
  for(let k=0;k<=256;k++)power[k]=r[k]**2+im[k]**2
  for(let m=0;m<80;m++){let sum=2**-24;for(const [k,w] of bands[m])sum+=power[k]*w;data[m*T+t]=Math.log(sum)}
 }
 for(let m=0;m<80;m++){const v=data.subarray(m*T,(m+1)*T);let mean=0,ss=0;for(const x of v)mean+=x/T;for(const x of v)ss+=(x-mean)**2;const sd=Math.sqrt(ss/Math.max(T-1,1))+1e-5;for(let i=0;i<T;i++)v[i]=(v[i]-mean)/sd}
 return new ort.Tensor('float32',data,[1,80,T])
}
self.onmessage=async({data})=>{try{
 if(data==='load'){
  vocab=await (await fetch(new URL('vocab.json',source))).json();allowed=vocab.map(p=>/^[▁\u0b00-\u0b7f]+$/u.test(p));allowed.push(true)
  session=await ort.InferenceSession.create(await model(),{executionProviders:['wasm'],graphOptimizationLevel:'basic',enableCpuMemArena:false,enableMemPattern:false})
  postMessage({ready:true});return
 }
 const input=features(data),result=await session.run({audio_signal:input,length:new ort.Tensor('int64',BigInt64Array.of(BigInt(input.dims[2])),[1])})
 const logits=result[session.outputNames[0]],size=logits.dims.at(-1);let prev=-1,text=''
 for(let i=0;i<logits.data.length;i+=size){let best=-Infinity,index=-1;for(let k=0;k<size;k++)if(allowed[k]&&logits.data[i+k]>best){best=logits.data[i+k];index=k}if(index!==prev&&index<vocab.length&&index>=0)text+=vocab[index];prev=index}
 postMessage({text:text.replaceAll('▁',' ').trim()})
 }catch(e){postMessage({error:String(e.message||e)})}}
