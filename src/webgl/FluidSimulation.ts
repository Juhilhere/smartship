import {
  bindTextureUnit,
  createHalfFloatTarget,
  drawFullscreenQuad,
  GLContext,
  ParallelCompileExt,
  PendingShaderProgram,
  RenderTarget,
  ShaderProgram,
  startShaderProgram,
} from './glRuntime';
import { FLUID_COSMOS_VS } from './shaders';

interface DoubleFBO {
  read: RenderTarget;
  write: RenderTarget;
  swap: () => void;
  dispose: () => void;
}

const SELF_SIMILAR_FORCE_FS = /* glsl */ `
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
`;

const SPLAT_FS = /* glsl */ `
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
`;

const DIFFUSE_FS = /* glsl */ `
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
`;

const CURL_FS = /* glsl */ `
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
`;

const VORTICITY_FS = /* glsl */ `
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
`;

const DIVERGENCE_FS = /* glsl */ `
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
`;

const PRESSURE_FS = /* glsl */ `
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
`;

const GRADIENT_SUBTRACT_FS = /* glsl */ `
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
`;

const ADVECT_FS = /* glsl */ `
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
`;

/**
 * Ultra-lightweight native WebGL2 Navier-Stokes Solver:
 * - 64x64 velocity/pressure grid, 128x128 dye grid (stepped at <= 30Hz)
 * - Async shader compilation via KHR_parallel_shader_compile
 */
export class FluidSimulation {
  public readonly supported: boolean = false;

  private readonly gl: GLContext;
  private readonly quadBuffer: WebGLBuffer;
  private readonly simRes = 64;
  private readonly dyeRes = 128;

  private readonly velocity: DoubleFBO | null = null;
  private readonly diffuseRef: RenderTarget | null = null;
  private readonly density: DoubleFBO | null = null;
  private readonly pressure: DoubleFBO | null = null;
  private readonly divergenceTarget: RenderTarget | null = null;
  private readonly curlTarget: RenderTarget | null = null;

  private readonly pendingProgs: PendingShaderProgram[] = [];
  private selfSimilarProg: ShaderProgram | null = null;
  private splatProg: ShaderProgram | null = null;
  private diffuseProg: ShaderProgram | null = null;
  private curlProg: ShaderProgram | null = null;
  private vorticityProg: ShaderProgram | null = null;
  private divProg: ShaderProgram | null = null;
  private pressureProg: ShaderProgram | null = null;
  private gradSubProg: ShaderProgram | null = null;
  private advectProg: ShaderProgram | null = null;
  private programsReady = false;
  private accumDt = 0;

  constructor(
    gl: GLContext,
    isWebGL2: boolean,
    quadBuffer: WebGLBuffer,
    parallelExt: ParallelCompileExt | null
  ) {
    this.gl = gl;
    this.quadBuffer = quadBuffer;

    if (!isWebGL2) return;
    const gl2 = gl as WebGL2RenderingContext;
    const hasFloat = Boolean(
      gl2.getExtension('EXT_color_buffer_float') || gl2.getExtension('EXT_color_buffer_half_float')
    );
    if (!hasFloat) return;

    const vel = this.createDoubleFBO(gl2, this.simRes, this.simRes, true);
    const diff = createHalfFloatTarget(gl2, this.simRes, this.simRes, true);
    const dens = this.createDoubleFBO(gl2, this.dyeRes, this.dyeRes, true);
    const pres = this.createDoubleFBO(gl2, this.simRes, this.simRes, false);
    const div = createHalfFloatTarget(gl2, this.simRes, this.simRes, false);
    const curl = createHalfFloatTarget(gl2, this.simRes, this.simRes, false);

    if (!vel || !diff || !dens || !pres || !div || !curl) {
      vel?.dispose();
      diff?.dispose();
      dens?.dispose();
      pres?.dispose();
      div?.dispose();
      curl?.dispose();
      return;
    }

    this.velocity = vel;
    this.diffuseRef = diff;
    this.density = dens;
    this.pressure = pres;
    this.divergenceTarget = div;
    this.curlTarget = curl;

    this.pendingProgs.push(
      startShaderProgram(gl2, FLUID_COSMOS_VS, SELF_SIMILAR_FORCE_FS, [
        'uTarget',
        'uAspect',
        'uCenter',
        'uTime',
        'uStrength',
        'uMaxMag',
      ], parallelExt),
      startShaderProgram(gl2, FLUID_COSMOS_VS, SPLAT_FS, [
        'uTarget',
        'uAspect',
        'uPoint',
        'uValue',
        'uRadius',
        'uMaxMag',
      ], parallelExt),
      startShaderProgram(gl2, FLUID_COSMOS_VS, DIFFUSE_FS, [
        'uSource',
        'uIter',
        'uTexelSize',
        'uAlpha',
      ], parallelExt),
      startShaderProgram(gl2, FLUID_COSMOS_VS, CURL_FS, ['uVelocity', 'uTexelSize'], parallelExt),
      startShaderProgram(gl2, FLUID_COSMOS_VS, VORTICITY_FS, [
        'uVelocity',
        'uCurl',
        'uTexelSize',
        'uCurlStrength',
        'uDt',
      ], parallelExt),
      startShaderProgram(gl2, FLUID_COSMOS_VS, DIVERGENCE_FS, ['uVelocity', 'uTexelSize'], parallelExt),
      startShaderProgram(gl2, FLUID_COSMOS_VS, PRESSURE_FS, [
        'uPressure',
        'uDivergence',
        'uTexelSize',
      ], parallelExt),
      startShaderProgram(gl2, FLUID_COSMOS_VS, GRADIENT_SUBTRACT_FS, [
        'uPressure',
        'uVelocity',
        'uTexelSize',
      ], parallelExt),
      startShaderProgram(gl2, FLUID_COSMOS_VS, ADVECT_FS, [
        'uVelocity',
        'uSource',
        'uTexelSize',
        'uDt',
        'uDissipation',
        'uSoftClamp',
      ], parallelExt)
    );

    this.supported = true;
  }

  public pollReady(): boolean {
    if (!this.supported) return true;
    if (this.programsReady) return true;
    const ready: ShaderProgram[] = [];
    for (let i = 0; i < this.pendingProgs.length; i++) {
      const p = this.pendingProgs[i].pollReady();
      if (!p) return false;
      ready.push(p);
    }
    this.selfSimilarProg = ready[0];
    this.splatProg = ready[1];
    this.diffuseProg = ready[2];
    this.curlProg = ready[3];
    this.vorticityProg = ready[4];
    this.divProg = ready[5];
    this.pressureProg = ready[6];
    this.gradSubProg = ready[7];
    this.advectProg = ready[8];
    this.programsReady = true;
    return true;
  }

  private createDoubleFBO(
    gl2: WebGL2RenderingContext,
    w: number,
    h: number,
    linear: boolean
  ): DoubleFBO | null {
    let a = createHalfFloatTarget(gl2, w, h, linear);
    let b = createHalfFloatTarget(gl2, w, h, linear);
    if (!a || !b) {
      a?.dispose();
      b?.dispose();
      return null;
    }
    return {
      get read() {
        return a!;
      },
      get write() {
        return b!;
      },
      swap() {
        const t = a;
        a = b;
        b = t;
      },
      dispose() {
        a?.dispose();
        b?.dispose();
      },
    };
  }

  private blit(target: RenderTarget): void {
    drawFullscreenQuad(this.gl, this.quadBuffer, target, target.width, target.height);
  }

  public splat(
    aspect: number,
    uvX: number,
    uvY: number,
    velX: number,
    velY: number,
    dyeR: number,
    dyeG: number,
    dyeB: number,
    radius = 0.0045
  ): void {
    if (!this.supported || !this.programsReady || !this.velocity || !this.density || !this.splatProg) {
      return;
    }
    const gl = this.gl;
    const u = this.splatProg.uniforms;

    gl.useProgram(this.splatProg.program);
    gl.uniform1f(u.uAspect, aspect);
    gl.uniform2f(u.uPoint, uvX, uvY);

    bindTextureUnit(gl, 0, this.velocity.read.texture, u.uTarget);
    gl.uniform3f(u.uValue, velX, velY, 0);
    gl.uniform1f(u.uRadius, radius);
    gl.uniform1f(u.uMaxMag, 15.0);
    this.blit(this.velocity.write);
    this.velocity.swap();

    bindTextureUnit(gl, 0, this.density.read.texture, u.uTarget);
    gl.uniform3f(u.uValue, dyeR, dyeG, dyeB);
    gl.uniform1f(u.uRadius, radius * 1.65);
    gl.uniform1f(u.uMaxMag, 1.2);
    this.blit(this.density.write);
    this.density.swap();
  }

  public step(dt: number, elapsed: number, aspect: number): void {
    if (!this.supported || !this.programsReady) return;
    this.accumDt += dt;
    // Cap FBO advection to ~30Hz to keep GPU work light
    if (this.accumDt < 0.031) return;
    const simStep = Math.min(this.accumDt, 0.04);
    this.accumDt = 0;

    if (
      !this.velocity ||
      !this.diffuseRef ||
      !this.density ||
      !this.pressure ||
      !this.divergenceTarget ||
      !this.curlTarget ||
      !this.selfSimilarProg ||
      !this.splatProg ||
      !this.diffuseProg ||
      !this.curlProg ||
      !this.vorticityProg ||
      !this.divProg ||
      !this.pressureProg ||
      !this.gradSubProg ||
      !this.advectProg
    ) {
      return;
    }

    const gl = this.gl;
    const invSim = 1 / this.simRes;
    const invDye = 1 / this.dyeRes;

    gl.useProgram(this.selfSimilarProg.program);
    bindTextureUnit(gl, 0, this.velocity.read.texture, this.selfSimilarProg.uniforms.uTarget);
    gl.uniform1f(this.selfSimilarProg.uniforms.uAspect, aspect);
    gl.uniform2f(this.selfSimilarProg.uniforms.uCenter, 0.5, 0.5);
    gl.uniform1f(this.selfSimilarProg.uniforms.uTime, elapsed);
    gl.uniform1f(this.selfSimilarProg.uniforms.uStrength, 0.16);
    gl.uniform1f(this.selfSimilarProg.uniforms.uMaxMag, 15.0);
    this.blit(this.velocity.write);
    this.velocity.swap();

    for (let k = 0; k < 2; k++) {
      const a = elapsed * (0.52 + k * 0.24) + k * Math.PI;
      const rx = 0.5 + Math.cos(a) * (0.28 / Math.max(aspect, 1));
      const ry = 0.5 + Math.sin(a) * 0.26;
      this.splat(
        aspect,
        rx,
        ry,
        -Math.sin(a) * 4.2,
        Math.cos(a) * 4.2,
        k === 0 ? 0.024 : 0.014,
        k === 0 ? 0.017 : 0.021,
        k === 0 ? 0.008 : 0.028,
        0.0055
      );
    }

    gl.useProgram(this.curlProg.program);
    bindTextureUnit(gl, 0, this.velocity.read.texture, this.curlProg.uniforms.uVelocity);
    gl.uniform2f(this.curlProg.uniforms.uTexelSize, invSim, invSim);
    this.blit(this.curlTarget);

    gl.useProgram(this.vorticityProg.program);
    bindTextureUnit(gl, 0, this.velocity.read.texture, this.vorticityProg.uniforms.uVelocity);
    bindTextureUnit(gl, 1, this.curlTarget.texture, this.vorticityProg.uniforms.uCurl);
    gl.uniform2f(this.vorticityProg.uniforms.uTexelSize, invSim, invSim);
    gl.uniform1f(this.vorticityProg.uniforms.uCurlStrength, 3.4);
    gl.uniform1f(this.vorticityProg.uniforms.uDt, simStep);
    this.blit(this.velocity.write);
    this.velocity.swap();

    gl.useProgram(this.splatProg.program);
    bindTextureUnit(gl, 0, this.velocity.read.texture, this.splatProg.uniforms.uTarget);
    gl.uniform1f(this.splatProg.uniforms.uAspect, aspect);
    gl.uniform2f(this.splatProg.uniforms.uPoint, 0.5, 0.5);
    gl.uniform3f(this.splatProg.uniforms.uValue, 0, 0, 0);
    gl.uniform1f(this.splatProg.uniforms.uRadius, 0.0045);
    gl.uniform1f(this.splatProg.uniforms.uMaxMag, 15.0);
    this.blit(this.diffuseRef);

    gl.useProgram(this.diffuseProg.program);
    bindTextureUnit(gl, 0, this.diffuseRef.texture, this.diffuseProg.uniforms.uSource);
    gl.uniform2f(this.diffuseProg.uniforms.uTexelSize, invSim, invSim);
    gl.uniform1f(this.diffuseProg.uniforms.uAlpha, 0.085);
    for (let i = 0; i < 2; i++) {
      bindTextureUnit(gl, 1, this.velocity.read.texture, this.diffuseProg.uniforms.uIter);
      this.blit(this.velocity.write);
      this.velocity.swap();
    }

    gl.useProgram(this.divProg.program);
    bindTextureUnit(gl, 0, this.velocity.read.texture, this.divProg.uniforms.uVelocity);
    gl.uniform2f(this.divProg.uniforms.uTexelSize, invSim, invSim);
    this.blit(this.divergenceTarget);

    gl.useProgram(this.pressureProg.program);
    bindTextureUnit(gl, 1, this.divergenceTarget.texture, this.pressureProg.uniforms.uDivergence);
    gl.uniform2f(this.pressureProg.uniforms.uTexelSize, invSim, invSim);
    for (let i = 0; i < 6; i++) {
      bindTextureUnit(gl, 0, this.pressure.read.texture, this.pressureProg.uniforms.uPressure);
      this.blit(this.pressure.write);
      this.pressure.swap();
    }

    gl.useProgram(this.gradSubProg.program);
    bindTextureUnit(gl, 0, this.pressure.read.texture, this.gradSubProg.uniforms.uPressure);
    bindTextureUnit(gl, 1, this.velocity.read.texture, this.gradSubProg.uniforms.uVelocity);
    gl.uniform2f(this.gradSubProg.uniforms.uTexelSize, invSim, invSim);
    this.blit(this.velocity.write);
    this.velocity.swap();

    gl.useProgram(this.advectProg.program);
    bindTextureUnit(gl, 0, this.velocity.read.texture, this.advectProg.uniforms.uVelocity);
    bindTextureUnit(gl, 1, this.velocity.read.texture, this.advectProg.uniforms.uSource);
    gl.uniform2f(this.advectProg.uniforms.uTexelSize, invSim, invSim);
    gl.uniform1f(this.advectProg.uniforms.uDt, simStep);
    gl.uniform1f(this.advectProg.uniforms.uDissipation, 0.986);
    gl.uniform1f(this.advectProg.uniforms.uSoftClamp, 0.0);
    this.blit(this.velocity.write);
    this.velocity.swap();

    bindTextureUnit(gl, 0, this.velocity.read.texture, this.advectProg.uniforms.uVelocity);
    bindTextureUnit(gl, 1, this.density.read.texture, this.advectProg.uniforms.uSource);
    gl.uniform2f(this.advectProg.uniforms.uTexelSize, invDye, invDye);
    gl.uniform1f(this.advectProg.uniforms.uDissipation, 0.964);
    gl.uniform1f(this.advectProg.uniforms.uSoftClamp, 1.0);
    this.blit(this.density.write);
    this.density.swap();
  }

  public getDensityTexture(): WebGLTexture | null {
    return this.density ? this.density.read.texture : null;
  }

  public getVelocityTexture(): WebGLTexture | null {
    return this.velocity ? this.velocity.read.texture : null;
  }

  public dispose(): void {
    this.velocity?.dispose();
    this.diffuseRef?.dispose();
    this.density?.dispose();
    this.pressure?.dispose();
    this.divergenceTarget?.dispose();
    this.curlTarget?.dispose();
    for (let i = 0; i < this.pendingProgs.length; i++) {
      this.pendingProgs[i].dispose();
    }
  }
}
