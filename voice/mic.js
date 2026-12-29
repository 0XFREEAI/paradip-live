class ParadipMic extends AudioWorkletProcessor {
 constructor(){super();this.frame=new Float32Array(640);this.used=0}
 process(inputs){
  const mono=inputs[0]?.[0]
  if(mono)for(const sample of mono){
   this.frame[this.used++]=sample
   if(this.used===640){this.port.postMessage(this.frame,[this.frame.buffer]);this.frame=new Float32Array(640);this.used=0}
  }
  return true
 }
}
registerProcessor('paradip-mic',ParadipMic)
