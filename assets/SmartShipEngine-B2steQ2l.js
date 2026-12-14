var e=class{inputDim=5;hiddenDim=8;w1;b1;w2;b2;w3;b3;mW2;vW2;mW3;vW3;mB3;vB3;h1;h2;inp;tmpUx=0;tmpUz=0;tmpOmega=0;tmpPsi=0;rs;rMin;rMax;gm;gridSize=48;gridExtent=6.5;fieldGrid;metrics;constructor(e=.64,t=1.38,n=6.2,r=1.72){this.rs=e,this.rMin=t,this.rMax=n,this.gm=r,this.w1=new Float64Array(this.hiddenDim*this.inputDim),this.b1=new Float64Array(this.hiddenDim),this.w2=new Float64Array(this.hiddenDim*this.hiddenDim),this.b2=new Float64Array(this.hiddenDim),this.w3=new Float64Array(this.hiddenDim),this.b3=new Float64Array(1),this.mW2=new Float64Array(this.w2.length),this.vW2=new Float64Array(this.w2.length),this.mW3=new Float64Array(this.w3.length),this.vW3=new Float64Array(this.w3.length),this.mB3=new Float64Array(1),this.vB3=new Float64Array(1),this.h1=new Float64Array(this.hiddenDim),this.h2=new Float64Array(this.hiddenDim),this.inp=new Float64Array(this.inputDim),this.initXavierWeights(),this.metrics=this.trainCollocation(6,3),this.fieldGrid=new Float64Array(this.gridSize*this.gridSize*4),this.populateFieldGrid()}deterministicRand(e){let t=Math.sin(e*12.9898+78.233)*43758.5453;return t-Math.floor(t)}initXavierWeights(){let e=1,t=Math.sqrt(2/(this.inputDim+this.hiddenDim));for(let n=0;n<this.w1.length;n++)this.w1[n]=(this.deterministicRand(e++)*2-1)*t;let n=Math.sqrt(2/(this.hiddenDim*2));for(let t=0;t<this.w2.length;t++)this.w2[t]=(this.deterministicRand(e++)*2-1)*n;let r=Math.sqrt(2/(this.hiddenDim+1));for(let t=0;t<this.w3.length;t++)this.w3[t]=(this.deterministicRand(e++)*2-1)*r}evalPsi(e,t){let n=Math.sqrt(e*e+t*t),r=n>1e-8?1/n:0,i=n>1e-8?e*r:1,a=n>1e-8?t*r:0,o=(n-this.rMin)/(this.rMax-this.rMin)*2-1;this.inp[0]=o,this.inp[1]=i,this.inp[2]=a,this.inp[3]=i*i-a*a,this.inp[4]=2*a*i;for(let e=0;e<this.hiddenDim;e++){let t=this.b1[e],n=e*this.inputDim;for(let e=0;e<this.inputDim;e++)t+=this.w1[n+e]*this.inp[e];this.h1[e]=Math.tanh(t)}for(let e=0;e<this.hiddenDim;e++){let t=this.b2[e],n=e*this.hiddenDim;for(let e=0;e<this.hiddenDim;e++)t+=this.w2[n+e]*this.h1[e];this.h2[e]=Math.tanh(t)}let s=this.b3[0];for(let e=0;e<this.hiddenDim;e++)s+=this.w3[e]*this.h2[e];let c=2*Math.sqrt(this.gm*Math.max(n-1.5*this.rs,.25)),l=Math.max(n-this.rMax,0)/1.4,u=l>0?Math.exp(-l*l):1;return(c+.08*s)*u}evalVelocityAndVorticityInto(e,t){let n=.015,r=this.evalPsi(e,t),i=this.evalPsi(e+n,t),a=this.evalPsi(e-n,t),o=this.evalPsi(e,t+n),s=this.evalPsi(e,t-n),c=(i-a)/(2*n),l=(o-s)/(2*n);this.tmpUx=-l,this.tmpUz=c,this.tmpOmega=-(i+a+o+s-4*r)/(n*n),this.tmpPsi=r}evalVelocityAndVorticity(e,t){return this.evalVelocityAndVorticityInto(e,t),{ux:this.tmpUx,uz:this.tmpUz,omega:this.tmpOmega,psi:this.tmpPsi}}computeLoss(e,t,n){let r=.03,i=1/(2*r),a=0;for(let o=0;o<n;o++){let n=e[o],s=t[o],c=Math.sqrt(n*n+s*s),l=Math.atan2(s,n);this.evalVelocityAndVorticityInto(n,s);let u=this.tmpUx,d=this.tmpUz,f=this.tmpOmega;this.evalVelocityAndVorticityInto(n+r,s);let p=this.tmpOmega;this.evalVelocityAndVorticityInto(n-r,s);let m=this.tmpOmega;this.evalVelocityAndVorticityInto(n,s+r);let h=this.tmpOmega;this.evalVelocityAndVorticityInto(n,s-r);let g=this.tmpOmega,_=(p-m)*i,v=(h-g)*i,y=(p+m+h+g-4*f)*1111.111111111111,b=.04*Math.sin(2*l-3.2*Math.log(Math.max(c,.5))),x=u*_+d*v-.008*y-b,S=Math.hypot(u,d)-Math.sqrt(this.gm/Math.max(c-1.5*this.rs,.25));a+=.22*x*x+S*S}return a/n}trainCollocation(e,t){let n=new Float64Array(e),r=new Float64Array(e);for(let t=0;t<e;t++){let i=(t+.5)/e,a=this.rMin+.15+i*(this.rMax-this.rMin-.35),o=t*2.3999632297;n[t]=Math.cos(o)*a,r[t]=Math.sin(o)*a}let i=this.computeLoss(n,r,e),a=.9,o=.999,s=.001,c=(e,t,n,r,i,s,c)=>{t[r]=a*t[r]+.09999999999999998*i,n[r]=o*n[r]+.0010000000000000009*i*i;let l=t[r]*s,u=n[r]*c;e[r]-=.015*l/(Math.sqrt(u)+1e-8)};for(let i=0;i<t;i++){let t=i+1,l=1/(1-a**t),u=1/(1-o**t),d=i*5%this.w3.length;for(let t=0;t<4;t++){let i=(d+t*2)%this.w3.length,a=this.w3[i];this.w3[i]=a+s;let o=this.computeLoss(n,r,e);this.w3[i]=a-s;let f=this.computeLoss(n,r,e);this.w3[i]=a,c(this.w3,this.mW3,this.vW3,i,(o-f)*500,l,u)}let f=this.b3[0];this.b3[0]=f+s;let p=this.computeLoss(n,r,e);this.b3[0]=f-s;let m=this.computeLoss(n,r,e);this.b3[0]=f,c(this.b3,this.mB3,this.vB3,0,(p-m)*500,l,u);let h=i*17%this.w2.length;for(let t=0;t<2;t++){let i=(h+t*7)%this.w2.length,a=this.w2[i];this.w2[i]=a+s;let o=this.computeLoss(n,r,e);this.w2[i]=a-s;let d=this.computeLoss(n,r,e);this.w2[i]=a,c(this.w2,this.mW2,this.vW2,i,(o-d)*500,l,u)}}return{epochs:t,initialLoss:i,finalLoss:this.computeLoss(n,r,e)}}populateFieldGrid(){let e=this.gridSize,t=this.gridExtent;for(let n=0;n<e;n++){let r=(n/(e-1)*2-1)*t;for(let i=0;i<e;i++){let a=(i/(e-1)*2-1)*t;this.evalVelocityAndVorticityInto(a,r);let o=(n*e+i)*4;this.fieldGrid[o]=this.tmpUx,this.fieldGrid[o+1]=this.tmpUz,this.fieldGrid[o+2]=this.tmpOmega,this.fieldGrid[o+3]=this.tmpPsi}}}sampleVelocityInto(e,t,n,r=0){let i=this.gridSize,a=this.gridExtent,o=Math.max(0,Math.min(1,e/(2*a)+.5))*(i-1),s=Math.max(0,Math.min(1,t/(2*a)+.5))*(i-1),c=Math.min(Math.floor(o),i-2),l=Math.min(Math.floor(s),i-2),u=o-c,d=s-l,f=(l*i+c)*4,p=(l*i+c+1)*4,m=((l+1)*i+c)*4,h=((l+1)*i+c+1)*4;n[r]=(this.fieldGrid[f]*(1-u)+this.fieldGrid[p]*u)*(1-d)+(this.fieldGrid[m]*(1-u)+this.fieldGrid[h]*u)*d,n[r+1]=(this.fieldGrid[f+1]*(1-u)+this.fieldGrid[p+1]*u)*(1-d)+(this.fieldGrid[m+1]*(1-u)+this.fieldGrid[h+1]*u)*d}bakeFieldData(){let e=this.gridSize,t=new Uint8Array(e*e*4),n=(e,t)=>{let n=Math.max(0,Math.min(1,e/t*.5+.5));return Math.round(n*255)};for(let r=0;r<e*e;r++){let e=r*4;t[e]=n(this.fieldGrid[e],4),t[e+1]=n(this.fieldGrid[e+1],4),t[e+2]=n(this.fieldGrid[e+2],10),t[e+3]=n(this.fieldGrid[e+3],8)}return{data:t,width:e,height:e}}},t=new Float32Array([-1,-1,3,-1,-1,3]);function n(e){let n={alpha:!1,antialias:!1,depth:!1,stencil:!1,powerPreference:`high-performance`},r=e.getContext(`webgl2`,n),i=r??e.getContext(`webgl`,n);if(!i)throw Error(`WebGL context unavailable`);let a=i.createBuffer();if(!a)throw Error(`Failed to allocate fullscreen geometry buffer`);i.bindBuffer(i.ARRAY_BUFFER,a),i.bufferData(i.ARRAY_BUFFER,t,i.STATIC_DRAW),i.disable(i.DEPTH_TEST),i.disable(i.CULL_FACE),i.disable(i.BLEND);let o=i.getExtension(`KHR_parallel_shader_compile`);return{gl:i,isWebGL2:!!r,quadBuffer:a,parallelExt:o}}function r(e,t,n){let r=e.createShader(t);if(!r)throw Error(`Failed to allocate WebGL shader`);return e.shaderSource(r,n),e.compileShader(r),r}function i(e,t,n,i,a){let o=r(e,e.VERTEX_SHADER,t),s=r(e,e.FRAGMENT_SHADER,n),c=e.createProgram();if(!c)throw e.deleteShader(o),e.deleteShader(s),Error(`Failed to allocate WebGL program`);e.attachShader(c,o),e.attachShader(c,s),e.bindAttribLocation(c,0,`aPosition`),e.linkProgram(c);let l=null,u=!1,d=!1,f=()=>{u||(u=!0,e.deleteShader(o),e.deleteShader(s))};return{pollReady:()=>{if(d)return null;if(l)return l;if(a&&!e.getProgramParameter(c,a.COMPLETION_STATUS_KHR))return null;if(!e.getProgramParameter(c,e.LINK_STATUS)){let t=e.getShaderParameter(o,e.COMPILE_STATUS)?``:e.getShaderInfoLog(o),n=e.getShaderParameter(s,e.COMPILE_STATUS)?``:e.getShaderInfoLog(s),r=e.getProgramInfoLog(c)||``;throw f(),e.deleteProgram(c),Error(n||t||r||`Shader link failed`)}f();let t={};for(let n=0;n<i.length;n++)t[i[n]]=e.getUniformLocation(c,i[n]);return l={program:c,uniforms:t,dispose:()=>{d||(d=!0,e.deleteProgram(c))}}},dispose:()=>{d||(d=!0,f(),e.deleteProgram(c))}}}function a(e,t,n,r){let i=e.createTexture(),a=e.createFramebuffer();if(!i||!a)return i&&e.deleteTexture(i),a&&e.deleteFramebuffer(a),null;let o=r?e.LINEAR:e.NEAREST;e.bindTexture(e.TEXTURE_2D,i),e.texParameteri(e.TEXTURE_2D,e.TEXTURE_MIN_FILTER,o),e.texParameteri(e.TEXTURE_2D,e.TEXTURE_MAG_FILTER,o),e.texParameteri(e.TEXTURE_2D,e.TEXTURE_WRAP_S,e.CLAMP_TO_EDGE),e.texParameteri(e.TEXTURE_2D,e.TEXTURE_WRAP_T,e.CLAMP_TO_EDGE),e.texImage2D(e.TEXTURE_2D,0,e.RGBA16F,t,n,0,e.RGBA,e.HALF_FLOAT,null),e.bindFramebuffer(e.FRAMEBUFFER,a),e.framebufferTexture2D(e.FRAMEBUFFER,e.COLOR_ATTACHMENT0,e.TEXTURE_2D,i,0);let s=e.checkFramebufferStatus(e.FRAMEBUFFER)===e.FRAMEBUFFER_COMPLETE;return e.bindFramebuffer(e.FRAMEBUFFER,null),e.bindTexture(e.TEXTURE_2D,null),s?{fbo:a,texture:i,width:t,height:n,dispose:()=>{e.deleteFramebuffer(a),e.deleteTexture(i)}}:(e.deleteFramebuffer(a),e.deleteTexture(i),null)}function o(e,t,n,r,i=!1){let a=e.createTexture();if(!a)throw Error(`Failed to allocate data texture`);let o=i?e.REPEAT:e.CLAMP_TO_EDGE;return e.bindTexture(e.TEXTURE_2D,a),e.texParameteri(e.TEXTURE_2D,e.TEXTURE_MIN_FILTER,e.LINEAR),e.texParameteri(e.TEXTURE_2D,e.TEXTURE_MAG_FILTER,e.LINEAR),e.texParameteri(e.TEXTURE_2D,e.TEXTURE_WRAP_S,o),e.texParameteri(e.TEXTURE_2D,e.TEXTURE_WRAP_T,o),e.texImage2D(e.TEXTURE_2D,0,e.RGBA,t,n,0,e.RGBA,e.UNSIGNED_BYTE,r),e.bindTexture(e.TEXTURE_2D,null),a}function s(e,t=128){let n=new Uint8Array(t*t*4),r=(e,r,i)=>{let a=new Float32Array(e*e);for(let e=0;e<a.length;e++){let t=Math.sin((e+r)*12.9898+78.233)*43758.5453;a[e]=t-Math.floor(t)}for(let r=0;r<t;r++){let o=r/t*e,s=Math.floor(o)%e,c=(s+1)%e,l=o-Math.floor(o),u=l*l*(3-2*l);for(let o=0;o<t;o++){let l=o/t*e,d=Math.floor(l)%e,f=(d+1)%e,p=l-Math.floor(l),m=p*p*(3-2*p),h=a[s*e+d],g=a[s*e+f],_=a[c*e+d],v=a[c*e+f],y=h+(g-h)*m,b=_+(v-_)*m;n[(r*t+o)*4+i]=Math.round((y+(b-y)*u)*255)}}};r(16,17,0),r(32,131,1),r(48,293,2);for(let e=3;e<n.length;e+=4)n[e]=255;return o(e,t,t,n,!0)}function c(e,t,n,r,i){e.activeTexture(e.TEXTURE0),e.bindTexture(e.TEXTURE_2D,t),e.texSubImage2D(e.TEXTURE_2D,0,0,0,n,r,e.RGBA,e.UNSIGNED_BYTE,i)}function l(e,t,n,r){e.activeTexture(e.TEXTURE0+t),e.bindTexture(e.TEXTURE_2D,n),r!==null&&e.uniform1i(r,t)}function u(e,t,n,r,i){e.bindFramebuffer(e.FRAMEBUFFER,n?n.fbo:null),e.viewport(0,0,n?n.width:r,n?n.height:i),e.bindBuffer(e.ARRAY_BUFFER,t),e.enableVertexAttribArray(0),e.vertexAttribPointer(0,2,e.FLOAT,!1,0,0),e.drawArrays(e.TRIANGLES,0,3)}var d=`
attribute vec2 aPosition;
varying vec2 vUv;
void main() {
  vUv = aPosition * 0.5 + 0.5;
  gl_Position = vec4(aPosition, 0.0, 1.0);
}
`,f=`
precision highp float;

uniform vec2 uResolution;
uniform float uTime;
uniform vec3 uCamPos;
uniform vec3 uCamTarget;
uniform vec3 uCamUp;
uniform float uFocalLen;
uniform float uInclinationRad;
uniform float uIscoRatio;
uniform float uHorizonFactor;
uniform float uKerrSpin;
uniform sampler2D uFluidDye;
uniform sampler2D uFluidVel;
uniform sampler2D uPinnField;
uniform sampler2D uParticleMap;
uniform sampler2D uNoiseTex;
uniform float uHasFluidFBO;
uniform float uPulse;

varying vec2 vUv;

float hash31(vec3 p) {
  p = fract(p * vec3(443.897, 441.423, 437.195));
  p += dot(p, p.yzx + 19.19);
  return fract((p.x + p.y) * p.z);
}

float texFbm(vec3 p) {
  vec2 uv1 = p.xy * 0.14 + vec2(p.z * 0.11, -p.z * 0.07);
  vec2 uv2 = p.xz * 0.27 - vec2(p.y * 0.19, p.z * 0.13);
  vec3 n1 = texture2D(uNoiseTex, uv1).rgb;
  vec3 n2 = texture2D(uNoiseTex, uv2).rgb;
  return n1.r * 0.52 + n2.g * 0.31 + n1.b * 0.17;
}

vec3 blackbodyColor(float tempK) {
  float t = clamp((tempK - 1600.0) / 10400.0, 0.0, 1.0);
  vec3 cLow = vec3(1.0, 0.26, 0.05);
  vec3 cMid = vec3(1.0, 0.72, 0.38);
  vec3 cWarm = vec3(1.0, 0.94, 0.88);
  vec3 cHot = vec3(0.75, 0.89, 1.0);
  vec3 ab = mix(cLow, cMid, smoothstep(0.0, 0.28, t));
  vec3 bc = mix(ab, cWarm, smoothstep(0.28, 0.56, t));
  return mix(bc, cHot, smoothstep(0.56, 1.0, t));
}

vec3 sampleCosmos(vec3 dir) {
  vec3 d = normalize(dir);
  vec3 col = vec3(0.003, 0.0045, 0.009);

  float planeTerm = d.y * 3.4 + d.x * 1.15 + 0.08;
  float galacticPlane = exp(-planeTerm * planeTerm);
  float nebula = texFbm(d * 3.6 + vec3(1.2, 0.4, -0.7));
  col += vec3(0.011, 0.018, 0.036) * galacticPlane * nebula;

  for (int layer = 0; layer < 2; layer++) {
    float scale = layer == 0 ? 78.0 : 156.0;
    vec3 p = d * scale;
    vec3 grid = floor(p);
    vec3 f = fract(p) - 0.5;
    float rnd = hash31(grid + float(layer) * 41.0);
    if (rnd > 0.978) {
      vec3 jitter = vec3(hash31(grid + 1.3), hash31(grid + 2.7), hash31(grid + 4.1)) - 0.5;
      float dist = length(f - jitter * 0.42);
      float intensity = smoothstep(0.16, 0.01, dist) * (rnd - 0.978) * 44.0;
      vec3 starTint = mix(vec3(1.0, 0.87, 0.72), vec3(0.76, 0.91, 1.0), fract(rnd * 113.7));
      col += starTint * intensity * (layer == 0 ? 1.15 : 0.68);
    }
  }
  return col;
}

mat3 rotateXMat(float a) {
  float c = cos(a);
  float s = sin(a);
  return mat3(
    1.0, 0.0, 0.0,
    0.0,   c,   s,
    0.0,  -s,   c
  );
}

vec3 geodesicAccel(vec3 p, vec3 dir, float rs, float h2, float rHorizon, vec3 spinAxis, float spin) {
  float r = length(p);
  float rSafe = max(r, rHorizon * 0.72);
  float r2 = rSafe * rSafe;
  float r3 = r2 * rSafe;
  float r5 = r3 * r2;
  vec3 schwarz = -1.5 * rs * h2 * p / r5;
  vec3 spinDrag = (spin * rs * rs / r3) * cross(spinAxis, dir) * 0.55;
  return schwarz + spinDrag;
}

void main() {
  vec2 aspect = vec2(uResolution.x / max(uResolution.y, 1.0), 1.0);
  vec2 uv = (vUv - 0.5) * 2.0 * aspect;

  vec3 roWorld = uCamPos;
  vec3 fwd = normalize(uCamTarget - roWorld);
  vec3 right = normalize(cross(fwd, normalize(uCamUp)));
  vec3 up = cross(right, fwd);

  vec3 rd = normalize(fwd * uFocalLen + right * uv.x + up * uv.y);
  vec3 pos = roWorld;
  vec3 dir = rd;

  float diskAlpha = 1.5708 - uInclinationRad;
  mat3 diskLocalToWorld = rotateXMat(diskAlpha);
  mat3 diskWorldToLocal = rotateXMat(-diskAlpha);
  vec3 spinAxis = diskLocalToWorld * vec3(0.0, -1.0, 0.0);

  float rs = 0.64;
  float rHorizon = rs * uHorizonFactor;
  float rInner = rs * uIscoRatio;
  float rOuter = rs * 10.2;

  vec3 accumGlow = vec3(0.0);
  vec3 photonGlow = vec3(0.0);
  float transmittance = 1.0;
  bool captured = false;

  vec3 angMom = cross(pos, dir);
  float h2 = dot(angMom, angMom);
  vec3 photonTint = vec3(1.0, 0.94, 0.89);

  for (int i = 0; i < 56; i++) {
    float r = length(pos);
    if (r < rHorizon * 1.01) {
      captured = true;
      break;
    }
    if ((r > 11.2 && dot(pos, dir) > 0.0) || transmittance < 0.025) {
      break;
    }

    vec3 dPos = diskWorldToLocal * pos;
    float absDiskY = abs(dPos.y);
    float diskR = length(dPos.xz);

    float stepBase = clamp(r * 0.115, 0.036, 0.68);
    float diskYNorm = absDiskY / 0.42;
    float diskZone = exp(-diskYNorm * diskYNorm) * (1.0 - smoothstep(rOuter * 0.85, rOuter * 1.32, diskR));
    float diskStep = clamp(absDiskY * 0.24 + 0.028, 0.028, stepBase);
    float dt = mix(stepBase, diskStep, diskZone);

    // 2nd-order Symplectic Midpoint Leapfrog (1 geodesicAccel evaluation per step)
    vec3 midPos = pos + dir * (0.5 * dt);
    vec3 accel = geodesicAccel(midPos, dir, rs, h2, rHorizon, spinAxis, uKerrSpin);
    vec3 nextDir = normalize(dir + accel * dt);
    vec3 nextPos = midPos + nextDir * (0.5 * dt);

    // Photon sphere emission at r_ph = 1.5 * r_s
    float phNorm = (r - 1.50 * rs) / (0.105 * rs);
    if (abs(phNorm) < 2.6) {
      float tangentMask = 1.0 - smoothstep(0.0, 0.42, abs(dot(pos / r, dir)));
      float photonRing = exp(-phNorm * phNorm) * tangentMask * 0.14;
      photonGlow += photonTint * photonRing * (1.0 + uPulse * 0.7) * transmittance;
    }

    float rRel = max(diskR / rInner, 1.0);
    float flareH = 0.048 * (0.88 + 0.12 * rRel * sqrt(sqrt(rRel)));
    if (absDiskY < flareH * 3.4 && diskR > rInner * 0.92 && diskR < rOuter) {
      vec3 dSample = diskWorldToLocal * midPos;
      float rDisk = length(dSample.xz);
      vec2 dNorm = dSample.xz / max(rDisk, 0.001);

      float rScaled = max(rDisk / rs, 0.8);
      float keplerOmega = 2.05 / (rScaled * sqrt(rScaled) + uKerrSpin * 0.35);
      float phase = uTime * keplerOmega;
      float cp = cos(phase);
      float sp = sin(phase);
      vec2 rotDir = vec2(dNorm.x * cp + dNorm.y * sp, dNorm.y * cp - dNorm.x * sp);

      vec2 diskFboUv = clamp(dSample.xz / (rOuter * 1.38) + 0.5, 0.01, 0.99);
      vec2 fieldUv = clamp(dSample.xz / 13.0 + 0.5, 0.004, 0.996);

      vec2 fVel = uHasFluidFBO > 0.5
        ? clamp(texture2D(uFluidVel, diskFboUv).xy * 0.018, -0.28, 0.28)
        : vec2(0.0);
      vec3 fDye = uHasFluidFBO > 0.5
        ? texture2D(uFluidDye, diskFboUv).rgb
        : vec3(0.0);

      vec4 pinnTex = texture2D(uPinnField, fieldUv);
      vec2 pinnVel = (pinnTex.xy * 2.0 - 1.0) * 4.0;
      float pinnVorticity = (pinnTex.z * 2.0 - 1.0) * 10.0;

      vec4 pSample = texture2D(uParticleMap, fieldUv);
      float pDensity = pSample.r;
      float pKinetic = pSample.g;

      vec2 flowWarp = fVel + clamp(pinnVel * 0.075, -0.22, 0.22);

      float logR = log(max(rDisk, 0.12));
      float warp = texFbm(vec3(
        rotDir.x * 2.3 + flowWarp.x,
        rotDir.y * 2.3 + flowWarp.y,
        logR * 2.8 - uTime * 0.18
      ));
      float cw = cos(warp * 1.75);
      float sw = sin(warp * 1.75);
      vec2 swirlDir = vec2(rotDir.x * cw - rotDir.y * sw, rotDir.y * cw + rotDir.x * sw);
      float filaments = texFbm(vec3(
        swirlDir.x * (rDisk * 2.15),
        swirlDir.y * (rDisk * 2.15),
        rDisk * 3.1 - uTime * 0.34
      ));
      float fineRings = 0.72 + 0.28 * sin(rDisk * 14.0 - uTime * 1.2 + warp * 4.2 + pinnVorticity * 0.25);

      float sin2Phi = 2.0 * dNorm.x * dNorm.y;
      float cos2Phi = dNorm.x * dNorm.x - dNorm.y * dNorm.y;
      float spiralArg = 3.4 * log(max(rDisk, 0.4)) + 2.0 * phase - pinnVorticity * 0.22;
      float sin2Spiral = sin2Phi * cos(spiralArg) - cos2Phi * sin(spiralArg);
      float mriHarmonic = (0.84 + 0.16 * sin2Spiral) * fineRings;

      float xRatio = clamp(rInner / max(rDisk, rInner), 0.0, 1.0);
      float sqrtX = sqrt(xRatio);
      float ssZeroTorque = sqrt(sqrt(max(1.0 - sqrtX, 0.0)));
      float tempProfile = sqrtX * sqrt(sqrtX) * ssZeroTorque;
      float innerEdge = smoothstep(rInner * 0.94, rInner * 1.14, rDisk);
      float outerFade = 1.0 - smoothstep(rOuter * 0.44, rOuter, rDisk);

      float vNorm = abs(dSample.y) / flareH;
      float verticalWeight = exp(-vNorm * vNorm);

      vec3 diskTanLocal = vec3(-dNorm.y, 0.0, dNorm.x);
      vec3 diskTanWorld = diskLocalToWorld * diskTanLocal;
      float beta = clamp(sqrt(0.5 * rs / max(rDisk - rHorizon, 0.22 * rs)) * 0.76, 0.0, 0.72);
      float gamma = inversesqrt(1.0 - beta * beta);
      float doppler = 1.0 / (gamma * (1.0 - beta * dot(diskTanWorld, -dir)));
      float gravShift = sqrt(max(1.0 - rs / max(rDisk, rs * 1.05), 0.05));
      float gFactor = doppler * gravShift;

      float obsTempK = (10400.0 * tempProfile + pKinetic * 2200.0 + clamp(length(fDye), 0.0, 1.0) * 1800.0) * gFactor;
      vec3 plasmaCol = blackbodyColor(obsTempK);

      float gClamped = clamp(gFactor, 0.30, 1.95);
      float liouville = gClamped * gClamped * gClamped;
      float fClamped = clamp(filaments, 0.0, 1.0);
      float structure = fClamped * (0.78 + 0.22 * fClamped) * mriHarmonic;
      float density = innerEdge * ssZeroTorque * outerFade * verticalWeight *
        (0.24 + 1.55 * structure + 0.95 * pDensity + dot(fDye, vec3(0.42)));

      vec3 emission = (plasmaCol + fDye * 0.36) * density * liouville * (1.16 + uPulse * 0.42) * (dt * 8.8);

      accumGlow += emission * transmittance;
      transmittance *= exp(-density * dt * 3.8);
    }

    pos = nextPos;
    dir = nextDir;
  }

  vec3 bg = captured ? vec3(0.0) : (sampleCosmos(dir) * transmittance + photonGlow);
  vec3 finalColor = bg + accumGlow;
  finalColor = finalColor / (1.0 + finalColor * 0.42);
  gl_FragColor = vec4(finalColor, 1.0);
}
`,p=`
precision highp float;
uniform sampler2D uTarget;
uniform float uAspect;
uniform vec2 uCenter;
uniform float uTime;
uniform float uStrength;
uniform float uMaxMag;
varying vec2 vUv;

void main() {
  vec4 base = texture2D(uTarget, vUv);
  vec2 d = vUv - uCenter;
  d.x *= uAspect;
  float r = length(d) + 1e-4;

  float envelope = exp(-r * r / 0.095);
  float pulseWave = 0.65 + 0.35 * sin(r * 18.0 - uTime * 2.4);
  vec2 tangent = vec2(-d.y, d.x) / r;
  vec2 radialIn = -d / r;

  vec2 force = (tangent * 0.85 + radialIn * 0.18 * sin(uTime * 1.3)) * envelope * pulseWave * uStrength;
  vec3 next = base.xyz + vec3(force, 0.0);
  float mag = length(next);
  if (mag > uMaxMag) next *= uMaxMag / mag;
  gl_FragColor = vec4(next, 1.0);
}
`,m=`
precision highp float;
uniform sampler2D uTarget;
uniform float uAspect;
uniform vec2 uPoint;
uniform vec3 uValue;
uniform float uRadius;
uniform float uMaxMag;
varying vec2 vUv;

void main() {
  vec4 base = texture2D(uTarget, vUv);
  vec2 p = vUv - uPoint;
  p.x *= uAspect;
  float splat = exp(-dot(p, p) / max(uRadius, 0.0001));
  vec3 next = base.xyz + splat * uValue;
  float mag = length(next);
  if (mag > uMaxMag) next *= uMaxMag / mag;
  gl_FragColor = vec4(next, 1.0);
}
`,h=`
precision highp float;
uniform sampler2D uSource;
uniform sampler2D uIter;
uniform vec2 uTexelSize;
uniform float uAlpha;
varying vec2 vUv;

void main() {
  vec3 x0 = texture2D(uSource, vUv).xyz;
  vec3 L = texture2D(uIter, vUv - vec2(uTexelSize.x, 0.0)).xyz;
  vec3 R = texture2D(uIter, vUv + vec2(uTexelSize.x, 0.0)).xyz;
  vec3 T = texture2D(uIter, vUv + vec2(0.0, uTexelSize.y)).xyz;
  vec3 B = texture2D(uIter, vUv - vec2(0.0, uTexelSize.y)).xyz;
  vec3 res = (x0 + uAlpha * (L + R + T + B)) / (1.0 + 4.0 * uAlpha);
  gl_FragColor = vec4(res, 1.0);
}
`,g=`
precision highp float;
uniform sampler2D uVelocity;
uniform vec2 uTexelSize;
varying vec2 vUv;

void main() {
  float L = texture2D(uVelocity, vUv - vec2(uTexelSize.x, 0.0)).y;
  float R = texture2D(uVelocity, vUv + vec2(uTexelSize.x, 0.0)).y;
  float T = texture2D(uVelocity, vUv + vec2(0.0, uTexelSize.y)).x;
  float B = texture2D(uVelocity, vUv - vec2(0.0, uTexelSize.y)).x;
  float vorticity = 0.5 * (R - L - T + B);
  gl_FragColor = vec4(vorticity, 0.0, 0.0, 1.0);
}
`,_=`
precision highp float;
uniform sampler2D uVelocity;
uniform sampler2D uCurl;
uniform vec2 uTexelSize;
uniform float uCurlStrength;
uniform float uDt;
varying vec2 vUv;

void main() {
  float L = abs(texture2D(uCurl, vUv - vec2(uTexelSize.x, 0.0)).x);
  float R = abs(texture2D(uCurl, vUv + vec2(uTexelSize.x, 0.0)).x);
  float T = abs(texture2D(uCurl, vUv + vec2(0.0, uTexelSize.y)).x);
  float B = abs(texture2D(uCurl, vUv - vec2(0.0, uTexelSize.y)).x);
  float C = texture2D(uCurl, vUv).x;

  vec2 gradW = 0.5 * vec2(R - L, T - B);
  vec2 N = gradW / (length(gradW) + 1e-4);
  vec2 fConf = vec2(N.y, -N.x) * C * uCurlStrength;

  vec2 vel = texture2D(uVelocity, vUv).xy + fConf * uDt;
  float spd = length(vel);
  if (spd > 15.0) vel *= 15.0 / spd;
  gl_FragColor = vec4(vel, 0.0, 1.0);
}
`,v=`
precision highp float;
uniform sampler2D uVelocity;
uniform vec2 uTexelSize;
varying vec2 vUv;

void main() {
  float L = texture2D(uVelocity, vUv - vec2(uTexelSize.x, 0.0)).x;
  float R = texture2D(uVelocity, vUv + vec2(uTexelSize.x, 0.0)).x;
  float T = texture2D(uVelocity, vUv + vec2(0.0, uTexelSize.y)).y;
  float B = texture2D(uVelocity, vUv - vec2(0.0, uTexelSize.y)).y;
  float div = 0.5 * (R - L + T - B);
  gl_FragColor = vec4(div, 0.0, 0.0, 1.0);
}
`,y=`
precision highp float;
uniform sampler2D uPressure;
uniform sampler2D uDivergence;
uniform vec2 uTexelSize;
varying vec2 vUv;

void main() {
  float L = texture2D(uPressure, vUv - vec2(uTexelSize.x, 0.0)).x;
  float R = texture2D(uPressure, vUv + vec2(uTexelSize.x, 0.0)).x;
  float T = texture2D(uPressure, vUv + vec2(0.0, uTexelSize.y)).x;
  float B = texture2D(uPressure, vUv - vec2(0.0, uTexelSize.y)).x;
  float div = texture2D(uDivergence, vUv).x;
  float pressure = (L + R + B + T - div) * 0.25;
  gl_FragColor = vec4(pressure, 0.0, 0.0, 1.0);
}
`,b=`
precision highp float;
uniform sampler2D uPressure;
uniform sampler2D uVelocity;
uniform vec2 uTexelSize;
varying vec2 vUv;

void main() {
  float L = texture2D(uPressure, vUv - vec2(uTexelSize.x, 0.0)).x;
  float R = texture2D(uPressure, vUv + vec2(uTexelSize.x, 0.0)).x;
  float T = texture2D(uPressure, vUv + vec2(0.0, uTexelSize.y)).x;
  float B = texture2D(uPressure, vUv - vec2(0.0, uTexelSize.y)).x;
  vec2 vel = texture2D(uVelocity, vUv).xy;
  vel.xy -= vec2(R - L, T - B) * 0.5;
  gl_FragColor = vec4(vel, 0.0, 1.0);
}
`,x=`
precision highp float;
uniform sampler2D uVelocity;
uniform sampler2D uSource;
uniform vec2 uTexelSize;
uniform float uDt;
uniform float uDissipation;
uniform float uSoftClamp;
varying vec2 vUv;

void main() {
  vec2 v1 = texture2D(uVelocity, vUv).xy;
  vec2 midUv = clamp(vUv - 0.5 * uDt * v1 * uTexelSize * 2.4, 0.002, 0.998);
  vec2 vMid = texture2D(uVelocity, midUv).xy;
  vec2 coord = clamp(vUv - uDt * vMid * uTexelSize * 2.4, 0.002, 0.998);

  vec3 res = texture2D(uSource, coord).xyz * uDissipation;
  if (uSoftClamp > 0.5) {
    res = res / (1.0 + max(res, 0.0) * 0.35);
  }
  gl_FragColor = vec4(res, 1.0);
}
`,S=class{supported=!1;gl;quadBuffer;simRes=64;dyeRes=128;velocity=null;diffuseRef=null;density=null;pressure=null;divergenceTarget=null;curlTarget=null;pendingProgs=[];selfSimilarProg=null;splatProg=null;diffuseProg=null;curlProg=null;vorticityProg=null;divProg=null;pressureProg=null;gradSubProg=null;advectProg=null;programsReady=!1;accumDt=0;constructor(e,t,n,r){if(this.gl=e,this.quadBuffer=n,!t)return;let o=e;if(!(o.getExtension(`EXT_color_buffer_float`)||o.getExtension(`EXT_color_buffer_half_float`)))return;let s=this.createDoubleFBO(o,this.simRes,this.simRes,!0),c=a(o,this.simRes,this.simRes,!0),l=this.createDoubleFBO(o,this.dyeRes,this.dyeRes,!0),u=this.createDoubleFBO(o,this.simRes,this.simRes,!1),f=a(o,this.simRes,this.simRes,!1),S=a(o,this.simRes,this.simRes,!1);!s||!c||!l||!u||!f||!S?(s?.dispose(),c?.dispose(),l?.dispose(),u?.dispose(),f?.dispose(),S?.dispose()):(this.velocity=s,this.diffuseRef=c,this.density=l,this.pressure=u,this.divergenceTarget=f,this.curlTarget=S,this.pendingProgs.push(i(o,d,p,[`uTarget`,`uAspect`,`uCenter`,`uTime`,`uStrength`,`uMaxMag`],r),i(o,d,m,[`uTarget`,`uAspect`,`uPoint`,`uValue`,`uRadius`,`uMaxMag`],r),i(o,d,h,[`uSource`,`uIter`,`uTexelSize`,`uAlpha`],r),i(o,d,g,[`uVelocity`,`uTexelSize`],r),i(o,d,_,[`uVelocity`,`uCurl`,`uTexelSize`,`uCurlStrength`,`uDt`],r),i(o,d,v,[`uVelocity`,`uTexelSize`],r),i(o,d,y,[`uPressure`,`uDivergence`,`uTexelSize`],r),i(o,d,b,[`uPressure`,`uVelocity`,`uTexelSize`],r),i(o,d,x,[`uVelocity`,`uSource`,`uTexelSize`,`uDt`,`uDissipation`,`uSoftClamp`],r)),this.supported=!0)}pollReady(){if(!this.supported||this.programsReady)return!0;let e=[];for(let t=0;t<this.pendingProgs.length;t++){let n=this.pendingProgs[t].pollReady();if(!n)return!1;e.push(n)}return this.selfSimilarProg=e[0],this.splatProg=e[1],this.diffuseProg=e[2],this.curlProg=e[3],this.vorticityProg=e[4],this.divProg=e[5],this.pressureProg=e[6],this.gradSubProg=e[7],this.advectProg=e[8],this.programsReady=!0,!0}createDoubleFBO(e,t,n,r){let i=a(e,t,n,r),o=a(e,t,n,r);return!i||!o?(i?.dispose(),o?.dispose(),null):{get read(){return i},get write(){return o},swap(){let e=i;i=o,o=e},dispose(){i?.dispose(),o?.dispose()}}}blit(e){u(this.gl,this.quadBuffer,e,e.width,e.height)}splat(e,t,n,r,i,a,o,s,c=.0045){if(!this.supported||!this.programsReady||!this.velocity||!this.density||!this.splatProg)return;let u=this.gl,d=this.splatProg.uniforms;u.useProgram(this.splatProg.program),u.uniform1f(d.uAspect,e),u.uniform2f(d.uPoint,t,n),l(u,0,this.velocity.read.texture,d.uTarget),u.uniform3f(d.uValue,r,i,0),u.uniform1f(d.uRadius,c),u.uniform1f(d.uMaxMag,15),this.blit(this.velocity.write),this.velocity.swap(),l(u,0,this.density.read.texture,d.uTarget),u.uniform3f(d.uValue,a,o,s),u.uniform1f(d.uRadius,c*1.65),u.uniform1f(d.uMaxMag,1.2),this.blit(this.density.write),this.density.swap()}step(e,t,n){if(!this.supported||!this.programsReady||(this.accumDt+=e,this.accumDt<.031))return;let r=Math.min(this.accumDt,.04);if(this.accumDt=0,!this.velocity||!this.diffuseRef||!this.density||!this.pressure||!this.divergenceTarget||!this.curlTarget||!this.selfSimilarProg||!this.splatProg||!this.diffuseProg||!this.curlProg||!this.vorticityProg||!this.divProg||!this.pressureProg||!this.gradSubProg||!this.advectProg)return;let i=this.gl,a=1/this.simRes,o=1/this.dyeRes;i.useProgram(this.selfSimilarProg.program),l(i,0,this.velocity.read.texture,this.selfSimilarProg.uniforms.uTarget),i.uniform1f(this.selfSimilarProg.uniforms.uAspect,n),i.uniform2f(this.selfSimilarProg.uniforms.uCenter,.5,.5),i.uniform1f(this.selfSimilarProg.uniforms.uTime,t),i.uniform1f(this.selfSimilarProg.uniforms.uStrength,.16),i.uniform1f(this.selfSimilarProg.uniforms.uMaxMag,15),this.blit(this.velocity.write),this.velocity.swap();for(let e=0;e<2;e++){let r=t*(.52+e*.24)+e*Math.PI,i=.5+.28/Math.max(n,1)*Math.cos(r),a=.5+Math.sin(r)*.26;this.splat(n,i,a,-Math.sin(r)*4.2,Math.cos(r)*4.2,e===0?.024:.014,e===0?.017:.021,e===0?.008:.028,.0055)}i.useProgram(this.curlProg.program),l(i,0,this.velocity.read.texture,this.curlProg.uniforms.uVelocity),i.uniform2f(this.curlProg.uniforms.uTexelSize,a,a),this.blit(this.curlTarget),i.useProgram(this.vorticityProg.program),l(i,0,this.velocity.read.texture,this.vorticityProg.uniforms.uVelocity),l(i,1,this.curlTarget.texture,this.vorticityProg.uniforms.uCurl),i.uniform2f(this.vorticityProg.uniforms.uTexelSize,a,a),i.uniform1f(this.vorticityProg.uniforms.uCurlStrength,3.4),i.uniform1f(this.vorticityProg.uniforms.uDt,r),this.blit(this.velocity.write),this.velocity.swap(),i.useProgram(this.splatProg.program),l(i,0,this.velocity.read.texture,this.splatProg.uniforms.uTarget),i.uniform1f(this.splatProg.uniforms.uAspect,n),i.uniform2f(this.splatProg.uniforms.uPoint,.5,.5),i.uniform3f(this.splatProg.uniforms.uValue,0,0,0),i.uniform1f(this.splatProg.uniforms.uRadius,.0045),i.uniform1f(this.splatProg.uniforms.uMaxMag,15),this.blit(this.diffuseRef),i.useProgram(this.diffuseProg.program),l(i,0,this.diffuseRef.texture,this.diffuseProg.uniforms.uSource),i.uniform2f(this.diffuseProg.uniforms.uTexelSize,a,a),i.uniform1f(this.diffuseProg.uniforms.uAlpha,.085);for(let e=0;e<2;e++)l(i,1,this.velocity.read.texture,this.diffuseProg.uniforms.uIter),this.blit(this.velocity.write),this.velocity.swap();i.useProgram(this.divProg.program),l(i,0,this.velocity.read.texture,this.divProg.uniforms.uVelocity),i.uniform2f(this.divProg.uniforms.uTexelSize,a,a),this.blit(this.divergenceTarget),i.useProgram(this.pressureProg.program),l(i,1,this.divergenceTarget.texture,this.pressureProg.uniforms.uDivergence),i.uniform2f(this.pressureProg.uniforms.uTexelSize,a,a);for(let e=0;e<6;e++)l(i,0,this.pressure.read.texture,this.pressureProg.uniforms.uPressure),this.blit(this.pressure.write),this.pressure.swap();i.useProgram(this.gradSubProg.program),l(i,0,this.pressure.read.texture,this.gradSubProg.uniforms.uPressure),l(i,1,this.velocity.read.texture,this.gradSubProg.uniforms.uVelocity),i.uniform2f(this.gradSubProg.uniforms.uTexelSize,a,a),this.blit(this.velocity.write),this.velocity.swap(),i.useProgram(this.advectProg.program),l(i,0,this.velocity.read.texture,this.advectProg.uniforms.uVelocity),l(i,1,this.velocity.read.texture,this.advectProg.uniforms.uSource),i.uniform2f(this.advectProg.uniforms.uTexelSize,a,a),i.uniform1f(this.advectProg.uniforms.uDt,r),i.uniform1f(this.advectProg.uniforms.uDissipation,.986),i.uniform1f(this.advectProg.uniforms.uSoftClamp,0),this.blit(this.velocity.write),this.velocity.swap(),l(i,0,this.velocity.read.texture,this.advectProg.uniforms.uVelocity),l(i,1,this.density.read.texture,this.advectProg.uniforms.uSource),i.uniform2f(this.advectProg.uniforms.uTexelSize,o,o),i.uniform1f(this.advectProg.uniforms.uDissipation,.964),i.uniform1f(this.advectProg.uniforms.uSoftClamp,1),this.blit(this.density.write),this.density.swap()}getDensityTexture(){return this.density?this.density.read.texture:null}getVelocityTexture(){return this.velocity?this.velocity.read.texture:null}dispose(){this.velocity?.dispose(),this.diffuseRef?.dispose(),this.density?.dispose(),this.pressure?.dispose(),this.divergenceTarget?.dispose(),this.curlTarget?.dispose();for(let e=0;e<this.pendingProgs.length;e++)this.pendingProgs[e].dispose()}};function C(e,t,n){return e<t?t:e>n?n:e}function w(e,t,n){return e+(t-e)*n}function T(e){return C(e,.02,.65)}var E=36e4,D=20.5,O=41,k=class{container;canvas;gl;gl2;quadBuffer;cosmosPending;cosmosProg=null;fluidSim;pinnSolver;pinnTex;noiseTex;fallbackTex;mapSize=48;mapExtent=6.5;particleFloatAccum;particleMapData;particleMapTex;rs=.64;iscoRatio=2.16;horizonFactor=.938;kerrSpin=.48;gm=1.72;incRad=76*Math.PI/180;diskAlpha;dCos;dSin;diskNormalY;diskNormalZ;spinAxisY;spinAxisZ;particleCount=400;simPos;simVel;pinnScratch=new Float64Array(2);accX=0;accY=0;accZ=0;config;scrollTarget=0;smoothScroll=0;pointerNdcX=0;pointerNdcY=0;pointerTargetNdcX=0;pointerTargetNdcY=0;lastDiskU=.5;lastDiskV=.5;hasPointerPrev=!1;isDragging=!1;dragLastX=0;dragLastY=0;dragYaw=0;dragPitch=0;pulse=0;viewWidth=1;viewHeight=1;renderWidth=1;renderHeight=1;adaptiveScale=1;pendingFence=null;gpuSubmitTime=0;gpuBusyCount=0;camPosX=0;camPosY=1.8;camPosZ=8.2;camTargetX=0;camUpX=0;camUpY=1;camUpZ=0;fovDeg=44;focalLen=1/Math.tan(44*Math.PI/360);rafId=0;lastFrameTime=performance.now();lastInteractionTime=performance.now();elapsed=0;firstFrameNotified=!1;disposed=!1;resizeObserver;onScrollUpdate;onReady;onError;constructor(t,r,a,c,l){this.container=t,this.config={...r},this.onScrollUpdate=a,this.onReady=c,this.onError=l,this.diskAlpha=1.5708-this.incRad,this.dCos=Math.cos(this.diskAlpha),this.dSin=Math.sin(this.diskAlpha),this.diskNormalY=this.dCos,this.diskNormalZ=this.dSin,this.spinAxisY=-this.dCos,this.spinAxisZ=-this.dSin,this.canvas=document.createElement(`canvas`),this.canvas.style.width=`100%`,this.canvas.style.height=`100%`,this.canvas.style.display=`block`,t.appendChild(this.canvas);let{gl:u,isWebGL2:p,quadBuffer:m,parallelExt:h}=n(this.canvas);this.gl=u,this.gl2=p?u:null,this.quadBuffer=m;let g=this.rs*this.iscoRatio;this.pinnSolver=new e(this.rs,g,6.2,this.gm);let _=this.pinnSolver.bakeFieldData();this.pinnTex=o(u,_.width,_.height,_.data),this.noiseTex=s(u,128),this.particleFloatAccum=new Float32Array(this.mapSize*this.mapSize*2),this.particleMapData=new Uint8Array(this.mapSize*this.mapSize*4);for(let e=3;e<this.particleMapData.length;e+=4)this.particleMapData[e]=255;this.particleMapTex=o(u,this.mapSize,this.mapSize,this.particleMapData),this.fallbackTex=o(u,1,1,new Uint8Array([0,0,0,255])),this.fluidSim=new S(u,p,m,h),this.cosmosPending=i(u,d,f,[`uResolution`,`uTime`,`uCamPos`,`uCamTarget`,`uCamUp`,`uFocalLen`,`uInclinationRad`,`uIscoRatio`,`uHorizonFactor`,`uKerrSpin`,`uFluidDye`,`uFluidVel`,`uPinnField`,`uParticleMap`,`uNoiseTex`,`uHasFluidFBO`,`uPulse`],h),this.simPos=new Float32Array(this.particleCount*3),this.simVel=new Float32Array(this.particleCount*3);for(let e=0;e<this.particleCount;e++)this.spawnParticle(e,!0);this.updateCanvasSize(),window.addEventListener(`pointermove`,this.handlePointerMove,{passive:!0}),window.addEventListener(`pointerdown`,this.handlePointerDown,{passive:!0}),window.addEventListener(`pointerup`,this.handlePointerUp,{passive:!0}),window.addEventListener(`scroll`,this.handleScroll,{passive:!0}),document.addEventListener(`visibilitychange`,this.handleVisibilityChange),this.resizeObserver=new ResizeObserver(()=>this.updateCanvasSize()),this.resizeObserver.observe(t),this.handleScroll(),this.animate()}getPINNMetrics(){return this.pinnSolver.metrics}spawnParticle(e,t){let n=e*3,r=this.iscoRatio*this.rs,i=9.5*this.rs,a=Math.random(),o=Math.max(r*1.04,2.25*this.rs),s=t?o+a**1.35*(i-o):i*(.84+Math.random()*.14),c=Math.random()*Math.PI*2,l=Math.cos(c),u=Math.sin(c),d=.024*(s/r)**1.125,f=(Math.random()-.5)*2*d,p=l*s,m=u*s;this.simPos[n]=p,this.simPos[n+1]=this.dCos*f-this.dSin*m,this.simPos[n+2]=this.dSin*f+this.dCos*m;let h=Math.sqrt(this.gm/Math.max(s-1.5*this.rs,.32*this.rs)),g=1+(Math.random()-.5)*.02,_=-u*h*g,v=l*h*g,y=(Math.random()-.5)*h*.01;this.simVel[n]=_,this.simVel[n+1]=this.dCos*y-this.dSin*v,this.simVel[n+2]=this.dSin*y+this.dCos*v}triggerPulse(){this.pulse=1,this.lastInteractionTime=performance.now();let e=this.viewWidth/Math.max(this.viewHeight,1);for(let t=0;t<4;t++){let n=t/4*Math.PI*2+this.elapsed;this.fluidSim.splat(e,.5+Math.cos(n)*.24,.5+Math.sin(n)*.24,-Math.sin(n)*14,Math.cos(n)*14,.1,.072,.028,.0065)}let t=this.dCos,n=this.dSin;for(let e=0;e<this.particleCount;e++){let r=e*3,i=this.simPos[r],a=this.simPos[r+1],o=this.simPos[r+2],s=-a*n+o*t,c=Math.hypot(i,s);if(c>this.rs*2.1&&c<this.rs*5.2){let e=-s/c,a=i/c,o=.14*Math.exp(-(((c-2.6*this.rs)/1.4)**2));this.simVel[r]+=e*o,this.simVel[r+1]+=-a*n*o,this.simVel[r+2]+=a*t*o}}}updateConfig(e){this.config={...this.config,...e}}handleScroll=()=>{this.lastInteractionTime=performance.now();let e=Math.max(document.documentElement.scrollHeight-window.innerHeight,1);this.scrollTarget=C(window.scrollY/e,0,1)};handleVisibilityChange=()=>{document.hidden?this.rafId&&=(cancelAnimationFrame(this.rafId),0):!this.disposed&&!this.rafId&&(this.lastFrameTime=performance.now(),this.animate())};handlePointerMove=e=>{this.lastInteractionTime=performance.now();let t=this.viewWidth,n=this.viewHeight,r=e.clientX/t*2-1,i=1-e.clientY/n*2;this.pointerTargetNdcX=r,this.pointerTargetNdcY=i;let a=t/n,o=this.camTargetX-this.camPosX,s=-this.camPosY,c=-this.camPosZ,l=Math.hypot(o,s,c)||1;o/=l,s/=l,c/=l;let u=s*this.camUpZ-c*this.camUpY,d=c*this.camUpX-o*this.camUpZ,f=o*this.camUpY-s*this.camUpX,p=Math.hypot(u,d,f)||1;u/=p,d/=p,f/=p;let m=d*c-f*s,h=f*o-u*c,g=u*s-d*o,_=r*a,v=o*this.focalLen+u*_+m*i,y=s*this.focalLen+d*_+h*i,b=c*this.focalLen+f*_+g*i,x=Math.hypot(v,y,b)||1;v/=x,y/=x,b/=x;let S=this.diskNormalY*y+this.diskNormalZ*b,w=!1,T=0,E=0,D=0,O=(r+1)*.5,k=(i+1)*.5;if(Math.abs(S)>1e-6){let e=-(this.diskNormalY*this.camPosY+this.diskNormalZ*this.camPosZ)/S;if(e>0){w=!0,T=this.camPosX+e*v,E=this.camPosY+e*y,D=this.camPosZ+e*b;let t=-E*this.dSin+D*this.dCos,n=this.rs*10.2*1.38;O=C(T/n+.5,.02,.98),k=C(t/n+.5,.02,.98)}}if(this.hasPointerPrev){let e=O-this.lastDiskU,t=k-this.lastDiskV,n=C(e*260,-14,14),r=C(t*260,-14,14);if(Math.abs(n)+Math.abs(r)>.25&&(this.fluidSim.splat(a,O,k,n,r,.07,.048,.02,.005),w))for(let e=0;e<this.particleCount;e+=2){let t=e*3,i=this.simPos[t]-T,a=this.simPos[t+1]-E,o=this.simPos[t+2]-D,s=i*i+a*a+o*o;if(s<1.2){let e=Math.exp(-s/.35)*.018;this.simVel[t]+=n*e,this.simVel[t+2]+=r*e}}}if(this.lastDiskU=O,this.lastDiskV=k,this.hasPointerPrev=!0,this.isDragging){let t=e.clientX-this.dragLastX,n=e.clientY-this.dragLastY;this.dragYaw+=t*.005,this.dragPitch=C(this.dragPitch+n*.004,-.45,.55),this.dragLastX=e.clientX,this.dragLastY=e.clientY}};handlePointerDown=e=>{let t=e.target;t&&t.closest(`button, a, input, select, textarea, label`)||(this.isDragging=!0,this.lastInteractionTime=performance.now(),this.dragLastX=e.clientX,this.dragLastY=e.clientY)};handlePointerUp=()=>{this.isDragging=!1};updateCanvasSize(){let e=Math.max(this.container.clientWidth,1),t=Math.max(this.container.clientHeight,1),n=Math.min(1,Math.sqrt(E/(e*t)))*this.adaptiveScale;this.viewWidth=e,this.viewHeight=t,this.renderWidth=Math.max(1,Math.round(e*n)),this.renderHeight=Math.max(1,Math.round(t*n)),this.canvas.width=this.renderWidth,this.canvas.height=this.renderHeight}animate=()=>{if(this.disposed||document.hidden)return;if(this.rafId=requestAnimationFrame(this.animate),!this.cosmosProg)try{let e=this.cosmosPending.pollReady(),t=this.fluidSim.pollReady();if(!e||!t)return;this.cosmosProg=e}catch{this.dispose(),this.onError?.();return}let e=this.gl2;if(e&&this.pendingFence){if(e.clientWaitSync(this.pendingFence,0,0)===e.TIMEOUT_EXPIRED){this.gpuBusyCount++,this.gpuBusyCount>=2&&this.adaptiveScale>.55&&(this.adaptiveScale=Math.max(.55,this.adaptiveScale-.08),this.updateCanvasSize());return}e.deleteSync(this.pendingFence),this.pendingFence=null,this.gpuBusyCount=0;let t=performance.now()-this.gpuSubmitTime;t>20&&this.adaptiveScale>.55?(this.adaptiveScale=Math.max(.55,this.adaptiveScale-.05),this.updateCanvasSize()):t<10&&this.adaptiveScale<1&&(this.adaptiveScale=Math.min(1,this.adaptiveScale+.03),this.updateCanvasSize())}let t=performance.now(),n=t-this.lastInteractionTime<1200||this.pulse>.01?D:O;if(this.firstFrameNotified&&t-this.lastFrameTime<n)return;let r=Math.min((t-this.lastFrameTime)/1e3,.055);this.lastFrameTime=t,this.elapsed+=r;let i=1-Math.exp(-r*5.5);this.pointerNdcX=w(this.pointerNdcX,this.pointerTargetNdcX,i),this.pointerNdcY=w(this.pointerNdcY,this.pointerTargetNdcY,i),this.smoothScroll=w(this.smoothScroll,this.scrollTarget,1-Math.exp(-r*5)),this.pulse=Math.max(0,this.pulse-r*.65);let a=this.viewWidth,o=a/Math.max(this.viewHeight,1),s=a<900;this.fluidSim.step(r,this.elapsed,o);let c=this.smoothScroll,d=w(s?10.6:8.5,s?7.6:6.15,c**.85),f=c*1.45+c*c*.85+this.dragYaw+(this.config.autoOrbit?Math.sin(this.elapsed*.1)*.06:0)+this.pointerNdcX*.14,p=C(.24-.145*Math.sin(c*Math.PI*.85)+.04*c*c+this.dragPitch+this.pointerNdcY*.08,-.42,.72),m=Math.cos(p),h=Math.sin(f)*m*d,g=Math.sin(p)*d,_=Math.cos(f)*m*d;this.camPosX=h,this.camPosY=this.dCos*g-this.dSin*_,this.camPosZ=this.dSin*g+this.dCos*_,this.camTargetX=(s?0:-.78)*Math.max(0,1-c/.35);let v=Math.sin(c*Math.PI)*.09,y=Math.sin(v),b=Math.cos(v);this.camUpX=y,this.camUpY=this.dCos*b,this.camUpZ=this.dSin*b;let x=T(Math.sqrt(this.gm/Math.max(d-1.5*this.rs,.5))*.24),S=Math.sqrt((1+x)/(1-x));this.fovDeg=C(43*S,43,60),this.focalLen=1/Math.tan(this.fovDeg*Math.PI/360),this.stepAndBakeParticles(Math.min(r,.028));let E=this.gl,k=this.cosmosProg.uniforms;if(E.useProgram(this.cosmosProg.program),E.uniform2f(k.uResolution,this.renderWidth,this.renderHeight),E.uniform1f(k.uTime,this.elapsed),E.uniform3f(k.uCamPos,this.camPosX,this.camPosY,this.camPosZ),E.uniform3f(k.uCamTarget,this.camTargetX,0,0),E.uniform3f(k.uCamUp,this.camUpX,this.camUpY,this.camUpZ),E.uniform1f(k.uFocalLen,this.focalLen),E.uniform1f(k.uInclinationRad,this.incRad),E.uniform1f(k.uIscoRatio,this.iscoRatio),E.uniform1f(k.uHorizonFactor,this.horizonFactor),E.uniform1f(k.uKerrSpin,this.kerrSpin),E.uniform1f(k.uHasFluidFBO,+!!this.fluidSim.supported),E.uniform1f(k.uPulse,this.pulse),l(E,0,this.fluidSim.getDensityTexture()??this.fallbackTex,k.uFluidDye),l(E,1,this.fluidSim.getVelocityTexture()??this.fallbackTex,k.uFluidVel),l(E,2,this.pinnTex,k.uPinnField),l(E,3,this.particleMapTex,k.uParticleMap),l(E,4,this.noiseTex,k.uNoiseTex),u(E,this.quadBuffer,null,this.renderWidth,this.renderHeight),e&&(this.pendingFence=e.fenceSync(e.SYNC_GPU_COMMANDS_COMPLETE,0),this.gpuSubmitTime=performance.now(),e.flush()),this.firstFrameNotified||(this.firstFrameNotified=!0,this.onReady?.()),this.onScrollUpdate){let e=this.rs*2.15/Math.max(d,1.2),t=1+1.8*e*e*e;this.onScrollUpdate(c,t)}};computeAccel(e,t,n,r,i,a,o){let s=e*e+t*t+n*n,c=Math.sqrt(s>.25?s:.25),l=1/c,u=c*c*c,d=u*c*c,f=t*a-n*i,p=n*r-e*a,m=e*i-t*r,h=f*f+p*p+m*m,g=-this.gm/u-1.5*this.rs*h/d,_=e*l,v=t*l,y=n*l,b=3*(this.spinAxisY*v+this.spinAxisZ*y),x=o/u,S=x*(-b*_),C=x*(this.spinAxisY-b*v),w=x*(this.spinAxisZ-b*y),T=i*w-a*C,E=a*S-r*w,D=r*C-i*S,O=-t*this.dSin+n*this.dCos;this.pinnSolver.sampleVelocityInto(e,O,this.pinnScratch,0);let k=this.pinnScratch[0],A=this.pinnScratch[1],j=.06;this.accX=e*g+T+(k-r)*j,this.accY=t*g+E+(-A*this.dSin-i)*j,this.accZ=n*g+D+(A*this.dCos-a)*j}stepAndBakeParticles(e){let t=this.rs,n=this.iscoRatio*t,r=this.kerrSpin*Math.sqrt(.5*this.gm*t*t*t)*1.45,i=e*.5,a=e/6,o=this.dCos,s=this.dSin,l=this.mapSize,u=1/(2*this.mapExtent),d=l-1,f=l-2;this.particleFloatAccum.fill(0);for(let c=0;c<this.particleCount;c++){let p=c*3,m=this.simPos[p],h=this.simPos[p+1],g=this.simPos[p+2],_=this.simVel[p],v=this.simVel[p+1],y=this.simVel[p+2];this.computeAccel(m,h,g,_,v,y,r);let b=this.accX,x=this.accY,S=this.accZ,C=_+b*i,w=v+x*i,T=y+S*i;this.computeAccel(m+_*i,h+v*i,g+y*i,C,w,T,r);let E=this.accX,D=this.accY,O=this.accZ,k=_+E*i,A=v+D*i,j=y+O*i;this.computeAccel(m+C*i,h+w*i,g+T*i,k,A,j,r);let M=this.accX,N=this.accY,P=this.accZ,F=_+M*e,I=v+N*e,L=y+P*e;this.computeAccel(m+k*e,h+A*e,g+j*e,F,I,L,r);let R=this.accX,z=this.accY,B=this.accZ,V=m+a*(_+2*C+2*k+F),H=h+a*(v+2*w+2*A+I),U=g+a*(y+2*T+2*j+L),W=_+a*(b+2*E+2*M+R),G=v+a*(x+2*D+2*N+z),K=y+a*(S+2*O+2*P+B),q=Math.sqrt(V*V+H*H+U*U);if(q<n*.94||q>10*t||!Number.isFinite(q)){this.spawnParticle(c,!1);continue}this.simPos[p]=V,this.simPos[p+1]=H,this.simPos[p+2]=U,this.simVel[p]=W,this.simVel[p+1]=G,this.simVel[p+2]=K;let J=-H*s+U*o,Y=(V*u+.5)*d,X=(J*u+.5)*d;if(Y>=1&&Y<f&&X>=1&&X<f){let e=Math.floor(Y),t=Math.floor(X),n=Y-e,r=X-t,i=Math.min(1,(W*W+G*G+K*K)*.28),a=(1-n)*(1-r),o=n*(1-r),s=(1-n)*r,c=n*r,u=(t*l+e)*2,d=u+2,f=((t+1)*l+e)*2,p=f+2;this.particleFloatAccum[u]+=a,this.particleFloatAccum[u+1]+=a*i,this.particleFloatAccum[d]+=o,this.particleFloatAccum[d+1]+=o*i,this.particleFloatAccum[f]+=s,this.particleFloatAccum[f+1]+=s*i,this.particleFloatAccum[p]+=c,this.particleFloatAccum[p+1]+=c*i}}let p=l*l;for(let e=0;e<p;e++){let t=e*2,n=e*4,r=this.particleFloatAccum[t],i=r>.001?this.particleFloatAccum[t+1]/r:0;this.particleMapData[n]=Math.min(255,Math.round(r*55)),this.particleMapData[n+1]=Math.min(255,Math.round(i*255))}c(this.gl,this.particleMapTex,l,l,this.particleMapData)}dispose(){this.disposed=!0,this.rafId&&cancelAnimationFrame(this.rafId),this.resizeObserver.disconnect(),window.removeEventListener(`pointermove`,this.handlePointerMove),window.removeEventListener(`pointerdown`,this.handlePointerDown),window.removeEventListener(`pointerup`,this.handlePointerUp),window.removeEventListener(`scroll`,this.handleScroll),document.removeEventListener(`visibilitychange`,this.handleVisibilityChange),this.gl2&&this.pendingFence&&(this.gl2.deleteSync(this.pendingFence),this.pendingFence=null),this.fluidSim.dispose(),this.cosmosPending.dispose(),this.gl.deleteTexture(this.pinnTex),this.gl.deleteTexture(this.noiseTex),this.gl.deleteTexture(this.particleMapTex),this.gl.deleteTexture(this.fallbackTex),this.gl.deleteBuffer(this.quadBuffer),this.canvas.parentNode===this.container&&this.container.removeChild(this.canvas)}};export{k as SmartShipEngine};