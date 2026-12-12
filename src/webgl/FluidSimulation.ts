import * as THREE from 'three';

interface DoubleFBO {
  read: THREE.WebGLRenderTarget;
  write: THREE.WebGLRenderTarget;
  swap: () => void;
  dispose: () => void;
}

const BASE_QUAD_VS = /* glsl */ `
varying vec2 vUv;
void main() {
  vUv = uv;
  gl_Position = vec4(position.xy, 0.0, 1.0);
}
`;

/**
 * Smooth Self-Similar Vortex External Force Injection f(x, t):
 * Inspired by Leray similarity scaling & OpenAI (2026) "Finite Time Blowup for Navier-Stokes"
 * where smooth oscillatory pulses concentrate rotational shear along an axisymmetric ring
 * while maintaining C^infty spatial smoothness.
 */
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

  // Smooth C^infty radial similarity profile + oscillatory ring pulse
  float envelope = exp(-r * r / 0.095);
  float pulseWave = 0.65 + 0.35 * sin(r * 18.0 - uTime * 2.4);
  vec2 tangent = vec2(-d.y, d.x) / r;
  vec2 radialIn = -d / r;

  // Inward spiral concentration balanced by smooth azimuthal shear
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

/**
 * Stam (1999) Implicit Viscous Diffusion Jacobi Step:
 * Solves (I - nu * dt * Laplacian) u_new = u_old via:
 *   u_{i,j}^{k+1} = (u_{i,j}^* + alpha * (u_L + u_R + u_T + u_B)) / (1 + 4 * alpha)
 */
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

/**
 * Fedkiw, Stam & Jensen (2001) Vorticity Confinement:
 * f_conf = eps * dx * (N x omega),  N = grad(|omega|) / |grad(|omega|)|
 */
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
  // N x (0, 0, C) = (N.y * C, -N.x * C)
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
  // RK2 midpoint semi-Lagrangian backtrace (2nd-order accurate in space & time)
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
 * Real-time GPU Navier-Stokes Solver:
 * - RK2 Midpoint Semi-Lagrangian Advection
 * - Smooth Self-Similar External Vortex Forcing (Leray / OpenAI 2026 forced blowup formulation)
 * - Stam (1999) Implicit Jacobi Viscous Diffusion (I - nu dt Laplacian) u = u*
 * - Fedkiw, Stam & Jensen (2001) Vorticity Confinement
 * - 24-iteration Hodge-Helmholtz Pressure Projection (div u = 0)
 */
export class FluidSimulation {
  public readonly supported: boolean;

  private readonly simRes = 256;
  private readonly dyeRes = 512;
  private readonly scene = new THREE.Scene();
  private readonly camera = new THREE.OrthographicCamera(-1, 1, 1, -1, 0, 1);
  private readonly quad: THREE.Mesh;

  private readonly velocity: DoubleFBO | null = null;
  private readonly diffuseRef: THREE.WebGLRenderTarget | null = null;
  private readonly density: DoubleFBO | null = null;
  private readonly pressure: DoubleFBO | null = null;
  private readonly divergenceTarget: THREE.WebGLRenderTarget | null = null;
  private readonly curlTarget: THREE.WebGLRenderTarget | null = null;

  private readonly selfSimilarMat: THREE.ShaderMaterial;
  private readonly splatMat: THREE.ShaderMaterial;
  private readonly diffuseMat: THREE.ShaderMaterial;
  private readonly curlMat: THREE.ShaderMaterial;
  private readonly vorticityMat: THREE.ShaderMaterial;
  private readonly divMat: THREE.ShaderMaterial;
  private readonly pressureMat: THREE.ShaderMaterial;
  private readonly gradSubMat: THREE.ShaderMaterial;
  private readonly advectMat: THREE.ShaderMaterial;

  constructor(renderer: THREE.WebGLRenderer) {
    const gl = renderer.getContext();
    const hasFloat = Boolean(
      renderer.capabilities.isWebGL2 &&
        (gl.getExtension('EXT_color_buffer_float') ||
          gl.getExtension('EXT_color_buffer_half_float'))
    );
    this.supported = hasFloat;

    this.selfSimilarMat = new THREE.ShaderMaterial({
      vertexShader: BASE_QUAD_VS,
      fragmentShader: SELF_SIMILAR_FORCE_FS,
      depthTest: false,
      depthWrite: false,
      uniforms: {
        uTarget: { value: null },
        uAspect: { value: 1.0 },
        uCenter: { value: new THREE.Vector2(0.5, 0.5) },
        uTime: { value: 0 },
        uStrength: { value: 0.2 },
        uMaxMag: { value: 15.0 },
      },
    });
    this.splatMat = new THREE.ShaderMaterial({
      vertexShader: BASE_QUAD_VS,
      fragmentShader: SPLAT_FS,
      depthTest: false,
      depthWrite: false,
      uniforms: {
        uTarget: { value: null },
        uAspect: { value: 1.0 },
        uPoint: { value: new THREE.Vector2(0.5, 0.5) },
        uValue: { value: new THREE.Vector3() },
        uRadius: { value: 0.0045 },
        uMaxMag: { value: 15.0 },
      },
    });
    this.diffuseMat = new THREE.ShaderMaterial({
      vertexShader: BASE_QUAD_VS,
      fragmentShader: DIFFUSE_FS,
      depthTest: false,
      depthWrite: false,
      uniforms: {
        uSource: { value: null },
        uIter: { value: null },
        uTexelSize: { value: new THREE.Vector2(1 / this.simRes, 1 / this.simRes) },
        uAlpha: { value: 0.08 },
      },
    });
    this.curlMat = new THREE.ShaderMaterial({
      vertexShader: BASE_QUAD_VS,
      fragmentShader: CURL_FS,
      depthTest: false,
      depthWrite: false,
      uniforms: {
        uVelocity: { value: null },
        uTexelSize: { value: new THREE.Vector2(1 / this.simRes, 1 / this.simRes) },
      },
    });
    this.vorticityMat = new THREE.ShaderMaterial({
      vertexShader: BASE_QUAD_VS,
      fragmentShader: VORTICITY_FS,
      depthTest: false,
      depthWrite: false,
      uniforms: {
        uVelocity: { value: null },
        uCurl: { value: null },
        uTexelSize: { value: new THREE.Vector2(1 / this.simRes, 1 / this.simRes) },
        uCurlStrength: { value: 3.4 },
        uDt: { value: 0.016 },
      },
    });
    this.divMat = new THREE.ShaderMaterial({
      vertexShader: BASE_QUAD_VS,
      fragmentShader: DIVERGENCE_FS,
      depthTest: false,
      depthWrite: false,
      uniforms: {
        uVelocity: { value: null },
        uTexelSize: { value: new THREE.Vector2(1 / this.simRes, 1 / this.simRes) },
      },
    });
    this.pressureMat = new THREE.ShaderMaterial({
      vertexShader: BASE_QUAD_VS,
      fragmentShader: PRESSURE_FS,
      depthTest: false,
      depthWrite: false,
      uniforms: {
        uPressure: { value: null },
        uDivergence: { value: null },
        uTexelSize: { value: new THREE.Vector2(1 / this.simRes, 1 / this.simRes) },
      },
    });
    this.gradSubMat = new THREE.ShaderMaterial({
      vertexShader: BASE_QUAD_VS,
      fragmentShader: GRADIENT_SUBTRACT_FS,
      depthTest: false,
      depthWrite: false,
      uniforms: {
        uPressure: { value: null },
        uVelocity: { value: null },
        uTexelSize: { value: new THREE.Vector2(1 / this.simRes, 1 / this.simRes) },
      },
    });
    this.advectMat = new THREE.ShaderMaterial({
      vertexShader: BASE_QUAD_VS,
      fragmentShader: ADVECT_FS,
      depthTest: false,
      depthWrite: false,
      uniforms: {
        uVelocity: { value: null },
        uSource: { value: null },
        uTexelSize: { value: new THREE.Vector2(1 / this.simRes, 1 / this.simRes) },
        uDt: { value: 0.016 },
        uDissipation: { value: 0.985 },
        uSoftClamp: { value: 0.0 },
      },
    });

    this.quad = new THREE.Mesh(new THREE.PlaneGeometry(2, 2), this.splatMat);
    this.scene.add(this.quad);

    if (hasFloat) {
      this.velocity = this.createDoubleFBO(this.simRes, this.simRes, THREE.LinearFilter);
      this.diffuseRef = this.createFBO(this.simRes, this.simRes, THREE.LinearFilter);
      this.density = this.createDoubleFBO(this.dyeRes, this.dyeRes, THREE.LinearFilter);
      this.pressure = this.createDoubleFBO(this.simRes, this.simRes, THREE.NearestFilter);
      this.divergenceTarget = this.createFBO(this.simRes, this.simRes, THREE.NearestFilter);
      this.curlTarget = this.createFBO(this.simRes, this.simRes, THREE.NearestFilter);
    }
  }

  private createFBO(w: number, h: number, filter: THREE.MagnificationTextureFilter): THREE.WebGLRenderTarget {
    return new THREE.WebGLRenderTarget(w, h, {
      type: THREE.HalfFloatType,
      format: THREE.RGBAFormat,
      minFilter: filter,
      magFilter: filter,
      depthBuffer: false,
      stencilBuffer: false,
    });
  }

  private createDoubleFBO(
    w: number,
    h: number,
    filter: THREE.MagnificationTextureFilter
  ): DoubleFBO {
    let a = this.createFBO(w, h, filter);
    let b = this.createFBO(w, h, filter);
    return {
      get read() {
        return a;
      },
      get write() {
        return b;
      },
      swap() {
        const t = a;
        a = b;
        b = t;
      },
      dispose() {
        a.dispose();
        b.dispose();
      },
    };
  }

  private blit(renderer: THREE.WebGLRenderer, mat: THREE.ShaderMaterial, target: THREE.WebGLRenderTarget): void {
    this.quad.material = mat;
    renderer.setRenderTarget(target);
    renderer.render(this.scene, this.camera);
  }

  public splat(
    renderer: THREE.WebGLRenderer,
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
    if (!this.supported || !this.velocity || !this.density) return;

    this.splatMat.uniforms.uTarget.value = this.velocity.read.texture;
    this.splatMat.uniforms.uAspect.value = aspect;
    (this.splatMat.uniforms.uPoint.value as THREE.Vector2).set(uvX, uvY);
    (this.splatMat.uniforms.uValue.value as THREE.Vector3).set(velX, velY, 0);
    this.splatMat.uniforms.uRadius.value = radius;
    this.splatMat.uniforms.uMaxMag.value = 15.0;
    this.blit(renderer, this.splatMat, this.velocity.write);
    this.velocity.swap();

    this.splatMat.uniforms.uTarget.value = this.density.read.texture;
    (this.splatMat.uniforms.uValue.value as THREE.Vector3).set(dyeR, dyeG, dyeB);
    this.splatMat.uniforms.uRadius.value = radius * 1.65;
    this.splatMat.uniforms.uMaxMag.value = 1.2;
    this.blit(renderer, this.splatMat, this.density.write);
    this.density.swap();
  }

  public step(renderer: THREE.WebGLRenderer, dt: number, elapsed: number, aspect: number): void {
    if (
      !this.supported ||
      !this.velocity ||
      !this.diffuseRef ||
      !this.density ||
      !this.pressure ||
      !this.divergenceTarget ||
      !this.curlTarget
    ) {
      return;
    }

    const simStep = Math.min(dt, 0.02);

    // 1. Apply smooth external self-similar oscillatory vortex forcing f(x, t)
    this.selfSimilarMat.uniforms.uTarget.value = this.velocity.read.texture;
    this.selfSimilarMat.uniforms.uAspect.value = aspect;
    this.selfSimilarMat.uniforms.uTime.value = elapsed;
    this.selfSimilarMat.uniforms.uStrength.value = 0.16;
    this.blit(renderer, this.selfSimilarMat, this.velocity.write);
    this.velocity.swap();

    // Gentle dual-phase tracer injection along the forced vortex shear annulus
    for (let k = 0; k < 2; k++) {
      const a = elapsed * (0.52 + k * 0.24) + k * Math.PI;
      const rx = 0.5 + Math.cos(a) * (0.28 / Math.max(aspect, 1));
      const ry = 0.5 + Math.sin(a) * 0.26;
      const tx = -Math.sin(a) * 4.2;
      const ty = Math.cos(a) * 4.2;
      this.splat(
        renderer,
        aspect,
        rx,
        ry,
        tx,
        ty,
        k === 0 ? 0.024 : 0.014,
        k === 0 ? 0.017 : 0.021,
        k === 0 ? 0.008 : 0.028,
        0.0055
      );
    }

    // 2. Fedkiw-Stam-Jensen (2001) Vorticity Confinement
    this.curlMat.uniforms.uVelocity.value = this.velocity.read.texture;
    this.blit(renderer, this.curlMat, this.curlTarget);

    this.vorticityMat.uniforms.uVelocity.value = this.velocity.read.texture;
    this.vorticityMat.uniforms.uCurl.value = this.curlTarget.texture;
    this.vorticityMat.uniforms.uDt.value = simStep;
    this.blit(renderer, this.vorticityMat, this.velocity.write);
    this.velocity.swap();

    // 3. Stam (1999) Implicit Viscous Diffusion: (I - nu * dt * Laplacian) u_new = u*
    // Copy current velocity into diffuseRef as the fixed RHS source u*
    this.splatMat.uniforms.uTarget.value = this.velocity.read.texture;
    (this.splatMat.uniforms.uValue.value as THREE.Vector3).set(0, 0, 0);
    this.splatMat.uniforms.uMaxMag.value = 15.0;
    this.blit(renderer, this.splatMat, this.diffuseRef);

    this.diffuseMat.uniforms.uSource.value = this.diffuseRef.texture;
    this.diffuseMat.uniforms.uAlpha.value = 0.085;
    for (let i = 0; i < 12; i++) {
      this.diffuseMat.uniforms.uIter.value = this.velocity.read.texture;
      this.blit(renderer, this.diffuseMat, this.velocity.write);
      this.velocity.swap();
    }

    // 4. Hodge-Helmholtz Pressure Projection (enforce div(u) = 0)
    this.divMat.uniforms.uVelocity.value = this.velocity.read.texture;
    this.blit(renderer, this.divMat, this.divergenceTarget);

    this.pressureMat.uniforms.uDivergence.value = this.divergenceTarget.texture;
    for (let i = 0; i < 24; i++) {
      this.pressureMat.uniforms.uPressure.value = this.pressure.read.texture;
      this.blit(renderer, this.pressureMat, this.pressure.write);
      this.pressure.swap();
    }

    this.gradSubMat.uniforms.uPressure.value = this.pressure.read.texture;
    this.gradSubMat.uniforms.uVelocity.value = this.velocity.read.texture;
    this.blit(renderer, this.gradSubMat, this.velocity.write);
    this.velocity.swap();

    // 5. RK2 Midpoint Advection of Velocity & Dye
    this.advectMat.uniforms.uVelocity.value = this.velocity.read.texture;
    this.advectMat.uniforms.uSource.value = this.velocity.read.texture;
    (this.advectMat.uniforms.uTexelSize.value as THREE.Vector2).set(1 / this.simRes, 1 / this.simRes);
    this.advectMat.uniforms.uDt.value = simStep;
    this.advectMat.uniforms.uDissipation.value = 0.986;
    this.advectMat.uniforms.uSoftClamp.value = 0.0;
    this.blit(renderer, this.advectMat, this.velocity.write);
    this.velocity.swap();

    this.advectMat.uniforms.uVelocity.value = this.velocity.read.texture;
    this.advectMat.uniforms.uSource.value = this.density.read.texture;
    (this.advectMat.uniforms.uTexelSize.value as THREE.Vector2).set(1 / this.dyeRes, 1 / this.dyeRes);
    this.advectMat.uniforms.uDissipation.value = 0.964;
    this.advectMat.uniforms.uSoftClamp.value = 1.0;
    this.blit(renderer, this.advectMat, this.density.write);
    this.density.swap();

    renderer.setRenderTarget(null);
  }

  public getDensityTexture(): THREE.Texture | null {
    return this.density ? this.density.read.texture : null;
  }

  public getVelocityTexture(): THREE.Texture | null {
    return this.velocity ? this.velocity.read.texture : null;
  }

  public dispose(): void {
    this.velocity?.dispose();
    this.diffuseRef?.dispose();
    this.density?.dispose();
    this.pressure?.dispose();
    this.divergenceTarget?.dispose();
    this.curlTarget?.dispose();
    this.quad.geometry.dispose();
    this.selfSimilarMat.dispose();
    this.splatMat.dispose();
    this.diffuseMat.dispose();
    this.curlMat.dispose();
    this.vorticityMat.dispose();
    this.divMat.dispose();
    this.pressureMat.dispose();
    this.gradSubMat.dispose();
    this.advectMat.dispose();
  }
}
