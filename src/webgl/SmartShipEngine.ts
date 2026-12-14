import { AccretionPINNSolver, PINNTrainingMetrics } from '../physics/pinnSolver';
import { FluidSimulation } from './FluidSimulation';
import {
  bindTextureUnit,
  createDataTexture2D,
  createGLContext,
  createPeriodicNoiseTexture,
  drawFullscreenQuad,
  GLContext,
  PendingShaderProgram,
  ShaderProgram,
  startShaderProgram,
  updateDataTexture2D,
} from './glRuntime';
import { FLUID_COSMOS_FS, FLUID_COSMOS_VS } from './shaders';
import { EngineConfig } from './types';

function clamp(v: number, min: number, max: number): number {
  return v < min ? min : v > max ? max : v;
}

function lerp(a: number, b: number, t: number): number {
  return a + (b - a) * t;
}

function clampBeta(v: number): number {
  return clamp(v, 0.02, 0.65);
}

const MAX_RENDER_PIXELS = 360_000;
const ACTIVE_FRAME_MS = 20.5; // ~48 FPS during scroll/pointer/pulse
const IDLE_FRAME_MS = 41.0; // ~24 FPS when resting to save battery & GPU

/**
 * Lightweight native WebGL2 Kerr-Schwarzschild & PINN-Navier-Stokes Engine:
 * - Non-blocking parallel shader compilation (`KHR_parallel_shader_compile`).
 * - WebGL2 `fenceSync` 1-frame-in-flight cap so the GPU command queue can never back up or freeze Windows/DWM.
 * - Capped pixel budget (<= 460K raymarched pixels) + dynamic GPU latency adaptive scaling.
 * - 600 zero-allocation RK4 particles baked into a 64x64 texture + auto-pause when tab hidden.
 */
export class SmartShipEngine {
  private readonly container: HTMLElement;
  private readonly canvas: HTMLCanvasElement;
  private readonly gl: GLContext;
  private readonly gl2: WebGL2RenderingContext | null;
  private readonly quadBuffer: WebGLBuffer;
  private readonly cosmosPending: PendingShaderProgram;
  private cosmosProg: ShaderProgram | null = null;
  private readonly fluidSim: FluidSimulation;
  private readonly pinnSolver: AccretionPINNSolver;
  private readonly pinnTex: WebGLTexture;
  private readonly noiseTex: WebGLTexture;
  private readonly fallbackTex: WebGLTexture;

  private readonly mapSize = 48;
  private readonly mapExtent = 6.5;
  private readonly particleFloatAccum: Float32Array;
  private readonly particleMapData: Uint8Array;
  private readonly particleMapTex: WebGLTexture;

  private readonly rs = 0.64;
  private readonly iscoRatio = 2.16;
  private readonly horizonFactor = 0.938;
  private readonly kerrSpin = 0.48;
  private readonly gm = 1.72;
  private readonly incRad = (76 * Math.PI) / 180;
  private readonly diskAlpha: number;
  private readonly dCos: number;
  private readonly dSin: number;
  private readonly diskNormalY: number;
  private readonly diskNormalZ: number;
  private readonly spinAxisY: number;
  private readonly spinAxisZ: number;

  private readonly particleCount = 400;
  private readonly simPos: Float32Array;
  private readonly simVel: Float32Array;
  private readonly pinnScratch = new Float64Array(2);
  private accX = 0;
  private accY = 0;
  private accZ = 0;

  private config: EngineConfig;
  private scrollTarget = 0;
  private smoothScroll = 0;

  private pointerNdcX = 0;
  private pointerNdcY = 0;
  private pointerTargetNdcX = 0;
  private pointerTargetNdcY = 0;
  private lastDiskU = 0.5;
  private lastDiskV = 0.5;
  private hasPointerPrev = false;

  private isDragging = false;
  private dragLastX = 0;
  private dragLastY = 0;
  private dragYaw = 0;
  private dragPitch = 0;
  private pulse = 0;

  private viewWidth = 1;
  private viewHeight = 1;
  private renderWidth = 1;
  private renderHeight = 1;
  private adaptiveScale = 1.0;
  private pendingFence: WebGLSync | null = null;
  private gpuSubmitTime = 0;
  private gpuBusyCount = 0;

  private camPosX = 0;
  private camPosY = 1.8;
  private camPosZ = 8.2;
  private camTargetX = 0;
  private camUpX = 0;
  private camUpY = 1;
  private camUpZ = 0;
  private fovDeg = 44;
  private focalLen = 1 / Math.tan((44 * Math.PI) / 360);

  private rafId = 0;
  private lastFrameTime = performance.now();
  private lastInteractionTime = performance.now();
  private elapsed = 0;
  private firstFrameNotified = false;
  private disposed = false;
  private readonly resizeObserver: ResizeObserver;
  private readonly onScrollUpdate?: (progress: number, tidalStretch: number) => void;
  private readonly onReady?: () => void;
  private readonly onError?: () => void;

  constructor(
    container: HTMLElement,
    initialConfig: EngineConfig,
    onScrollUpdate?: (progress: number, tidalStretch: number) => void,
    onReady?: () => void,
    onError?: () => void
  ) {
    this.container = container;
    this.config = { ...initialConfig };
    this.onScrollUpdate = onScrollUpdate;
    this.onReady = onReady;
    this.onError = onError;

    this.diskAlpha = 1.5708 - this.incRad;
    this.dCos = Math.cos(this.diskAlpha);
    this.dSin = Math.sin(this.diskAlpha);
    this.diskNormalY = this.dCos;
    this.diskNormalZ = this.dSin;
    this.spinAxisY = -this.dCos;
    this.spinAxisZ = -this.dSin;

    this.canvas = document.createElement('canvas');
    this.canvas.style.width = '100%';
    this.canvas.style.height = '100%';
    this.canvas.style.display = 'block';
    container.appendChild(this.canvas);

    const { gl, isWebGL2, quadBuffer, parallelExt } = createGLContext(this.canvas);
    this.gl = gl;
    this.gl2 = isWebGL2 ? (gl as WebGL2RenderingContext) : null;
    this.quadBuffer = quadBuffer;

    // 1. Train divergence-free PINN & upload RGBA8 field + tileable noise textures
    const rIsco = this.rs * this.iscoRatio;
    this.pinnSolver = new AccretionPINNSolver(this.rs, rIsco, 6.2, this.gm);
    const pinnData = this.pinnSolver.bakeFieldData();
    this.pinnTex = createDataTexture2D(gl, pinnData.width, pinnData.height, pinnData.data);
    this.noiseTex = createPeriodicNoiseTexture(gl, 128);

    // 2. Allocate 64x64 live equatorial particle accumulation texture
    this.particleFloatAccum = new Float32Array(this.mapSize * this.mapSize * 2);
    this.particleMapData = new Uint8Array(this.mapSize * this.mapSize * 4);
    for (let i = 3; i < this.particleMapData.length; i += 4) {
      this.particleMapData[i] = 255;
    }
    this.particleMapTex = createDataTexture2D(
      gl,
      this.mapSize,
      this.mapSize,
      this.particleMapData
    );
    this.fallbackTex = createDataTexture2D(gl, 1, 1, new Uint8Array([0, 0, 0, 255]));

    // 3. Lightweight GPU Navier-Stokes FBO solver (async shader compile)
    this.fluidSim = new FluidSimulation(gl, isWebGL2, quadBuffer, parallelExt);

    // 4. Main Kerr-Schwarzschild raymarcher (async shader compile)
    this.cosmosPending = startShaderProgram(
      gl,
      FLUID_COSMOS_VS,
      FLUID_COSMOS_FS,
      [
        'uResolution',
        'uTime',
        'uCamPos',
        'uCamTarget',
        'uCamUp',
        'uFocalLen',
        'uInclinationRad',
        'uIscoRatio',
        'uHorizonFactor',
        'uKerrSpin',
        'uFluidDye',
        'uFluidVel',
        'uPinnField',
        'uParticleMap',
        'uNoiseTex',
        'uHasFluidFBO',
        'uPulse',
      ],
      parallelExt
    );

    // 5. Initialize 600 Relativistic N-Body Particles
    this.simPos = new Float32Array(this.particleCount * 3);
    this.simVel = new Float32Array(this.particleCount * 3);
    for (let i = 0; i < this.particleCount; i++) {
      this.spawnParticle(i, true);
    }

    this.updateCanvasSize();

    window.addEventListener('pointermove', this.handlePointerMove, { passive: true });
    window.addEventListener('pointerdown', this.handlePointerDown, { passive: true });
    window.addEventListener('pointerup', this.handlePointerUp, { passive: true });
    window.addEventListener('scroll', this.handleScroll, { passive: true });
    document.addEventListener('visibilitychange', this.handleVisibilityChange);

    this.resizeObserver = new ResizeObserver(() => this.updateCanvasSize());
    this.resizeObserver.observe(container);

    this.handleScroll();
    this.animate();
  }

  public getPINNMetrics(): PINNTrainingMetrics {
    return this.pinnSolver.metrics;
  }

  private spawnParticle(i: number, randomRadius: boolean): void {
    const ix = i * 3;
    const isco = this.iscoRatio * this.rs;
    const rOuter = 9.5 * this.rs;

    const u = Math.random();
    const rMin = Math.max(isco * 1.04, 2.25 * this.rs);
    const r = randomRadius
      ? rMin + Math.pow(u, 1.35) * (rOuter - rMin)
      : rOuter * (0.84 + Math.random() * 0.14);
    const angle = Math.random() * Math.PI * 2;
    const cosA = Math.cos(angle);
    const sinA = Math.sin(angle);

    const scaleH = 0.024 * Math.pow(r / isco, 1.125);
    const yLocal = (Math.random() - 0.5) * 2.0 * scaleH;
    const xLocal = cosA * r;
    const zLocal = sinA * r;

    this.simPos[ix] = xLocal;
    this.simPos[ix + 1] = this.dCos * yLocal - this.dSin * zLocal;
    this.simPos[ix + 2] = this.dSin * yLocal + this.dCos * zLocal;

    const vCirc = Math.sqrt(this.gm / Math.max(r - 1.5 * this.rs, 0.32 * this.rs));
    const eccPerturb = 1 + (Math.random() - 0.5) * 0.02;
    const vxLocal = -sinA * vCirc * eccPerturb;
    const vzLocal = cosA * vCirc * eccPerturb;
    const vyLocal = (Math.random() - 0.5) * vCirc * 0.01;

    this.simVel[ix] = vxLocal;
    this.simVel[ix + 1] = this.dCos * vyLocal - this.dSin * vzLocal;
    this.simVel[ix + 2] = this.dSin * vyLocal + this.dCos * vzLocal;
  }

  public triggerPulse(): void {
    this.pulse = 1.0;
    this.lastInteractionTime = performance.now();
    const aspect = this.viewWidth / Math.max(this.viewHeight, 1);
    for (let k = 0; k < 4; k++) {
      const a = (k / 4) * Math.PI * 2 + this.elapsed;
      this.fluidSim.splat(
        aspect,
        0.5 + Math.cos(a) * 0.24,
        0.5 + Math.sin(a) * 0.24,
        -Math.sin(a) * 14,
        Math.cos(a) * 14,
        0.10,
        0.072,
        0.028,
        0.0065
      );
    }

    const dCos = this.dCos;
    const dSin = this.dSin;
    for (let i = 0; i < this.particleCount; i++) {
      const ix = i * 3;
      const x = this.simPos[ix];
      const y = this.simPos[ix + 1];
      const z = this.simPos[ix + 2];
      const zLoc = -y * dSin + z * dCos;
      const r = Math.hypot(x, zLoc);
      if (r > this.rs * 2.1 && r < this.rs * 5.2) {
        const tx = -zLoc / r;
        const tz = x / r;
        const boost = 0.14 * Math.exp(-Math.pow((r - 2.6 * this.rs) / 1.4, 2));
        this.simVel[ix] += tx * boost;
        this.simVel[ix + 1] += -tz * dSin * boost;
        this.simVel[ix + 2] += tz * dCos * boost;
      }
    }
  }

  public updateConfig(next: Partial<EngineConfig>): void {
    this.config = { ...this.config, ...next };
  }

  private handleScroll = (): void => {
    this.lastInteractionTime = performance.now();
    const maxScroll = Math.max(document.documentElement.scrollHeight - window.innerHeight, 1);
    this.scrollTarget = clamp(window.scrollY / maxScroll, 0, 1);
  };

  private handleVisibilityChange = (): void => {
    if (document.hidden) {
      if (this.rafId) {
        cancelAnimationFrame(this.rafId);
        this.rafId = 0;
      }
    } else if (!this.disposed && !this.rafId) {
      this.lastFrameTime = performance.now();
      this.animate();
    }
  };

  private handlePointerMove = (e: PointerEvent): void => {
    this.lastInteractionTime = performance.now();
    const w = this.viewWidth;
    const h = this.viewHeight;
    const ndcX = (e.clientX / w) * 2 - 1;
    const ndcY = 1 - (e.clientY / h) * 2;
    this.pointerTargetNdcX = ndcX;
    this.pointerTargetNdcY = ndcY;

    const aspect = w / h;
    let fwdX = this.camTargetX - this.camPosX;
    let fwdY = -this.camPosY;
    let fwdZ = -this.camPosZ;
    const fwdLen = Math.hypot(fwdX, fwdY, fwdZ) || 1;
    fwdX /= fwdLen;
    fwdY /= fwdLen;
    fwdZ /= fwdLen;

    let rx = fwdY * this.camUpZ - fwdZ * this.camUpY;
    let ry = fwdZ * this.camUpX - fwdX * this.camUpZ;
    let rz = fwdX * this.camUpY - fwdY * this.camUpX;
    const rLen = Math.hypot(rx, ry, rz) || 1;
    rx /= rLen;
    ry /= rLen;
    rz /= rLen;

    const ux = ry * fwdZ - rz * fwdY;
    const uy = rz * fwdX - rx * fwdZ;
    const uz = rx * fwdY - ry * fwdX;

    const ndcAspectX = ndcX * aspect;
    let rdX = fwdX * this.focalLen + rx * ndcAspectX + ux * ndcY;
    let rdY = fwdY * this.focalLen + ry * ndcAspectX + uy * ndcY;
    let rdZ = fwdZ * this.focalLen + rz * ndcAspectX + uz * ndcY;
    const rdLen = Math.hypot(rdX, rdY, rdZ) || 1;
    rdX /= rdLen;
    rdY /= rdLen;
    rdZ /= rdLen;

    const denom = this.diskNormalY * rdY + this.diskNormalZ * rdZ;
    let hitDisk = false;
    let hitX = 0;
    let hitY = 0;
    let hitZ = 0;
    let uDisk = (ndcX + 1) * 0.5;
    let vDisk = (ndcY + 1) * 0.5;

    if (Math.abs(denom) > 1e-6) {
      const t = -(this.diskNormalY * this.camPosY + this.diskNormalZ * this.camPosZ) / denom;
      if (t > 0) {
        hitDisk = true;
        hitX = this.camPosX + t * rdX;
        hitY = this.camPosY + t * rdY;
        hitZ = this.camPosZ + t * rdZ;
        const hitLocalZ = -hitY * this.dSin + hitZ * this.dCos;
        const scaleUV = this.rs * 10.2 * 1.38;
        uDisk = clamp(hitX / scaleUV + 0.5, 0.02, 0.98);
        vDisk = clamp(hitLocalZ / scaleUV + 0.5, 0.02, 0.98);
      }
    }

    if (this.hasPointerPrev) {
      const dx = uDisk - this.lastDiskU;
      const dy = vDisk - this.lastDiskV;
      const vx = clamp(dx * 260, -14, 14);
      const vy = clamp(dy * 260, -14, 14);
      if (Math.abs(vx) + Math.abs(vy) > 0.25) {
        this.fluidSim.splat(aspect, uDisk, vDisk, vx, vy, 0.07, 0.048, 0.02, 0.005);

        if (hitDisk) {
          const impulseScale = 0.018;
          for (let i = 0; i < this.particleCount; i += 2) {
            const ix = i * 3;
            const px = this.simPos[ix] - hitX;
            const py = this.simPos[ix + 1] - hitY;
            const pz = this.simPos[ix + 2] - hitZ;
            const d2 = px * px + py * py + pz * pz;
            if (d2 < 1.2) {
              const weight = Math.exp(-d2 / 0.35) * impulseScale;
              this.simVel[ix] += vx * weight;
              this.simVel[ix + 2] += vy * weight;
            }
          }
        }
      }
    }
    this.lastDiskU = uDisk;
    this.lastDiskV = vDisk;
    this.hasPointerPrev = true;

    if (this.isDragging) {
      const ddx = e.clientX - this.dragLastX;
      const ddy = e.clientY - this.dragLastY;
      this.dragYaw += ddx * 0.005;
      this.dragPitch = clamp(this.dragPitch + ddy * 0.004, -0.45, 0.55);
      this.dragLastX = e.clientX;
      this.dragLastY = e.clientY;
    }
  };

  private handlePointerDown = (e: PointerEvent): void => {
    const target = e.target as HTMLElement | null;
    if (target && target.closest('button, a, input, select, textarea, label')) {
      return;
    }
    this.isDragging = true;
    this.lastInteractionTime = performance.now();
    this.dragLastX = e.clientX;
    this.dragLastY = e.clientY;
  };

  private handlePointerUp = (): void => {
    this.isDragging = false;
  };

  private updateCanvasSize(): void {
    const width = Math.max(this.container.clientWidth, 1);
    const height = Math.max(this.container.clientHeight, 1);
    const pixelCapScale = Math.min(1, Math.sqrt(MAX_RENDER_PIXELS / (width * height)));
    const scale = pixelCapScale * this.adaptiveScale;

    this.viewWidth = width;
    this.viewHeight = height;
    this.renderWidth = Math.max(1, Math.round(width * scale));
    this.renderHeight = Math.max(1, Math.round(height * scale));
    this.canvas.width = this.renderWidth;
    this.canvas.height = this.renderHeight;
  }

  private animate = (): void => {
    if (this.disposed || document.hidden) return;
    this.rafId = requestAnimationFrame(this.animate);

    // Poll async shader compilation without blocking main thread
    if (!this.cosmosProg) {
      try {
        const prog = this.cosmosPending.pollReady();
        const fluidReady = this.fluidSim.pollReady();
        if (!prog || !fluidReady) return;
        this.cosmosProg = prog;
      } catch {
        this.dispose();
        this.onError?.();
        return;
      }
    }

    // Backpressure guard: allow at most 1 GPU frame in flight so GPU queue never saturates Windows DWM
    const gl2 = this.gl2;
    if (gl2 && this.pendingFence) {
      const status = gl2.clientWaitSync(this.pendingFence, 0, 0);
      if (status === gl2.TIMEOUT_EXPIRED) {
        this.gpuBusyCount++;
        if (this.gpuBusyCount >= 2 && this.adaptiveScale > 0.55) {
          this.adaptiveScale = Math.max(0.55, this.adaptiveScale - 0.08);
          this.updateCanvasSize();
        }
        return;
      }
      gl2.deleteSync(this.pendingFence);
      this.pendingFence = null;
      this.gpuBusyCount = 0;

      const gpuElapsed = performance.now() - this.gpuSubmitTime;
      if (gpuElapsed > 20 && this.adaptiveScale > 0.55) {
        this.adaptiveScale = Math.max(0.55, this.adaptiveScale - 0.05);
        this.updateCanvasSize();
      } else if (gpuElapsed < 10 && this.adaptiveScale < 1.0) {
        this.adaptiveScale = Math.min(1.0, this.adaptiveScale + 0.03);
        this.updateCanvasSize();
      }
    }

    const now = performance.now();
    const isInteractive = now - this.lastInteractionTime < 1200 || this.pulse > 0.01;
    const minFrameMs = isInteractive ? ACTIVE_FRAME_MS : IDLE_FRAME_MS;
    if (this.firstFrameNotified && now - this.lastFrameTime < minFrameMs) {
      return;
    }

    const dt = Math.min((now - this.lastFrameTime) / 1000, 0.055);
    this.lastFrameTime = now;
    this.elapsed += dt;

    const pointerBlend = 1 - Math.exp(-dt * 5.5);
    this.pointerNdcX = lerp(this.pointerNdcX, this.pointerTargetNdcX, pointerBlend);
    this.pointerNdcY = lerp(this.pointerNdcY, this.pointerTargetNdcY, pointerBlend);
    this.smoothScroll = lerp(this.smoothScroll, this.scrollTarget, 1 - Math.exp(-dt * 5.0));
    this.pulse = Math.max(0, this.pulse - dt * 0.65);

    const width = this.viewWidth;
    const aspect = width / Math.max(this.viewHeight, 1);
    const isNarrow = width < 900;

    // 1. Step Navier-Stokes Fluid FBO (internally throttled <= 30Hz)
    this.fluidSim.step(dt, this.elapsed, aspect);

    // 2. Relativistic Observer Orbital Inspiral in Disk Reference Frame
    const s = this.smoothScroll;
    const rStart = isNarrow ? 10.6 : 8.5;
    const rEnd = isNarrow ? 7.6 : 6.15;
    const camRadius = lerp(rStart, rEnd, Math.pow(s, 0.85));

    const inspiralAzimuth = s * 1.45 + s * s * 0.85 + this.dragYaw;
    const idleDrift = this.config.autoOrbit ? Math.sin(this.elapsed * 0.1) * 0.06 : 0;
    const phi = inspiralAzimuth + idleDrift + this.pointerNdcX * 0.14;

    const elevDip = 0.24 - 0.145 * Math.sin(s * Math.PI * 0.85) + 0.04 * s * s;
    const diskElev = clamp(
      elevDip + this.dragPitch + this.pointerNdcY * 0.08,
      -0.42,
      0.72
    );

    const cosE = Math.cos(diskElev);
    const localCamX = Math.sin(phi) * cosE * camRadius;
    const localCamY = Math.sin(diskElev) * camRadius;
    const localCamZ = Math.cos(phi) * cosE * camRadius;

    this.camPosX = localCamX;
    this.camPosY = this.dCos * localCamY - this.dSin * localCamZ;
    this.camPosZ = this.dSin * localCamY + this.dCos * localCamZ;

    this.camTargetX = (isNarrow ? 0 : -0.78) * Math.max(0, 1 - s / 0.35);

    const bankRoll = Math.sin(s * Math.PI) * 0.09;
    const upLocalX = Math.sin(bankRoll);
    const upLocalY = Math.cos(bankRoll);
    this.camUpX = upLocalX;
    this.camUpY = this.dCos * upLocalY;
    this.camUpZ = this.dSin * upLocalY;

    const betaObs = clampBeta(Math.sqrt(this.gm / Math.max(camRadius - 1.5 * this.rs, 0.5)) * 0.24);
    const aberrationScale = Math.sqrt((1 + betaObs) / (1 - betaObs));
    this.fovDeg = clamp(43 * aberrationScale, 43, 60);
    this.focalLen = 1 / Math.tan((this.fovDeg * Math.PI) / 360);

    // 3. Step N-body Kerr-Schwarzschild + PINN particles into uParticleMap
    this.stepAndBakeParticles(Math.min(dt, 0.028));

    // 4. Render curved spacetime raymarcher directly to screen
    const gl = this.gl;
    const u = this.cosmosProg.uniforms;
    gl.useProgram(this.cosmosProg.program);
    gl.uniform2f(u.uResolution, this.renderWidth, this.renderHeight);
    gl.uniform1f(u.uTime, this.elapsed);
    gl.uniform3f(u.uCamPos, this.camPosX, this.camPosY, this.camPosZ);
    gl.uniform3f(u.uCamTarget, this.camTargetX, 0, 0);
    gl.uniform3f(u.uCamUp, this.camUpX, this.camUpY, this.camUpZ);
    gl.uniform1f(u.uFocalLen, this.focalLen);
    gl.uniform1f(u.uInclinationRad, this.incRad);
    gl.uniform1f(u.uIscoRatio, this.iscoRatio);
    gl.uniform1f(u.uHorizonFactor, this.horizonFactor);
    gl.uniform1f(u.uKerrSpin, this.kerrSpin);
    gl.uniform1f(u.uHasFluidFBO, this.fluidSim.supported ? 1.0 : 0.0);
    gl.uniform1f(u.uPulse, this.pulse);

    bindTextureUnit(gl, 0, this.fluidSim.getDensityTexture() ?? this.fallbackTex, u.uFluidDye);
    bindTextureUnit(gl, 1, this.fluidSim.getVelocityTexture() ?? this.fallbackTex, u.uFluidVel);
    bindTextureUnit(gl, 2, this.pinnTex, u.uPinnField);
    bindTextureUnit(gl, 3, this.particleMapTex, u.uParticleMap);
    bindTextureUnit(gl, 4, this.noiseTex, u.uNoiseTex);

    drawFullscreenQuad(gl, this.quadBuffer, null, this.renderWidth, this.renderHeight);

    if (gl2) {
      this.pendingFence = gl2.fenceSync(gl2.SYNC_GPU_COMMANDS_COMPLETE, 0);
      this.gpuSubmitTime = performance.now();
      gl2.flush();
    }

    if (!this.firstFrameNotified) {
      this.firstFrameNotified = true;
      this.onReady?.();
    }

    if (this.onScrollUpdate) {
      const ratio = (this.rs * 2.15) / Math.max(camRadius, 1.2);
      const localStretch = 1 + 1.8 * ratio * ratio * ratio;
      this.onScrollUpdate(s, localStretch);
    }
  };

  private computeAccel(
    x: number,
    y: number,
    z: number,
    vx: number,
    vy: number,
    vz: number,
    ltScale: number
  ): void {
    const r2 = x * x + y * y + z * z;
    const r = Math.sqrt(r2 > 0.25 ? r2 : 0.25);
    const invR = 1 / r;
    const r3 = r * r * r;
    const r5 = r3 * r * r;

    const hx = y * vz - z * vy;
    const hy = z * vx - x * vz;
    const hz = x * vy - y * vx;
    const h2 = hx * hx + hy * hy + hz * hz;

    const factor = -this.gm / r3 - (1.5 * this.rs * h2) / r5;

    const rx = x * invR;
    const ry = y * invR;
    const rz = z * invR;
    const sDotR3 = 3 * (this.spinAxisY * ry + this.spinAxisZ * rz);
    const gmFactor = ltScale / r3;
    const bgX = gmFactor * (-sDotR3 * rx);
    const bgY = gmFactor * (this.spinAxisY - sDotR3 * ry);
    const bgZ = gmFactor * (this.spinAxisZ - sDotR3 * rz);

    const ltX = vy * bgZ - vz * bgY;
    const ltY = vz * bgX - vx * bgZ;
    const ltZ = vx * bgY - vy * bgX;

    const zLocal = -y * this.dSin + z * this.dCos;
    this.pinnSolver.sampleVelocityInto(x, zLocal, this.pinnScratch, 0);
    const ux = this.pinnScratch[0];
    const uz = this.pinnScratch[1];
    const dragCoeff = 0.06;

    this.accX = x * factor + ltX + (ux - vx) * dragCoeff;
    this.accY = y * factor + ltY + (-uz * this.dSin - vy) * dragCoeff;
    this.accZ = z * factor + ltZ + (uz * this.dCos - vz) * dragCoeff;
  }

  private stepAndBakeParticles(dt: number): void {
    const rs = this.rs;
    const isco = this.iscoRatio * rs;
    const ltScale = this.kerrSpin * Math.sqrt(0.5 * this.gm * rs * rs * rs) * 1.45;
    const halfDt = dt * 0.5;
    const dt6 = dt / 6;
    const dCos = this.dCos;
    const dSin = this.dSin;

    const N = this.mapSize;
    const invTwoExt = 1 / (2 * this.mapExtent);
    const nMinus1 = N - 1;
    const nMinus2 = N - 2;
    this.particleFloatAccum.fill(0);

    for (let i = 0; i < this.particleCount; i++) {
      const ix = i * 3;
      const x0 = this.simPos[ix];
      const y0 = this.simPos[ix + 1];
      const z0 = this.simPos[ix + 2];
      const vx0 = this.simVel[ix];
      const vy0 = this.simVel[ix + 1];
      const vz0 = this.simVel[ix + 2];

      this.computeAccel(x0, y0, z0, vx0, vy0, vz0, ltScale);
      const ax1 = this.accX;
      const ay1 = this.accY;
      const az1 = this.accZ;

      const vx2 = vx0 + ax1 * halfDt;
      const vy2 = vy0 + ay1 * halfDt;
      const vz2 = vz0 + az1 * halfDt;
      this.computeAccel(
        x0 + vx0 * halfDt,
        y0 + vy0 * halfDt,
        z0 + vz0 * halfDt,
        vx2,
        vy2,
        vz2,
        ltScale
      );
      const ax2 = this.accX;
      const ay2 = this.accY;
      const az2 = this.accZ;

      const vx3 = vx0 + ax2 * halfDt;
      const vy3 = vy0 + ay2 * halfDt;
      const vz3 = vz0 + az2 * halfDt;
      this.computeAccel(
        x0 + vx2 * halfDt,
        y0 + vy2 * halfDt,
        z0 + vz2 * halfDt,
        vx3,
        vy3,
        vz3,
        ltScale
      );
      const ax3 = this.accX;
      const ay3 = this.accY;
      const az3 = this.accZ;

      const vx4 = vx0 + ax3 * dt;
      const vy4 = vy0 + ay3 * dt;
      const vz4 = vz0 + az3 * dt;
      this.computeAccel(x0 + vx3 * dt, y0 + vy3 * dt, z0 + vz3 * dt, vx4, vy4, vz4, ltScale);
      const ax4 = this.accX;
      const ay4 = this.accY;
      const az4 = this.accZ;

      const px = x0 + dt6 * (vx0 + 2 * vx2 + 2 * vx3 + vx4);
      const py = y0 + dt6 * (vy0 + 2 * vy2 + 2 * vy3 + vy4);
      const pz = z0 + dt6 * (vz0 + 2 * vz2 + 2 * vz3 + vz4);
      const vx = vx0 + dt6 * (ax1 + 2 * ax2 + 2 * ax3 + ax4);
      const vy = vy0 + dt6 * (ay1 + 2 * ay2 + 2 * ay3 + ay4);
      const vz = vz0 + dt6 * (az1 + 2 * az2 + 2 * az3 + az4);

      const r = Math.sqrt(px * px + py * py + pz * pz);
      if (r < isco * 0.94 || r > 10.0 * rs || !Number.isFinite(r)) {
        this.spawnParticle(i, false);
        continue;
      }

      this.simPos[ix] = px;
      this.simPos[ix + 1] = py;
      this.simPos[ix + 2] = pz;
      this.simVel[ix] = vx;
      this.simVel[ix + 1] = vy;
      this.simVel[ix + 2] = vz;

      const zLocal = -py * dSin + pz * dCos;
      const u = (px * invTwoExt + 0.5) * nMinus1;
      const v = (zLocal * invTwoExt + 0.5) * nMinus1;
      if (u >= 1 && u < nMinus2 && v >= 1 && v < nMinus2) {
        const ix0 = Math.floor(u);
        const iy0 = Math.floor(v);
        const fx = u - ix0;
        const fy = v - iy0;
        const speedNorm = Math.min(1, (vx * vx + vy * vy + vz * vz) * 0.28);

        const w00 = (1 - fx) * (1 - fy);
        const w10 = fx * (1 - fy);
        const w01 = (1 - fx) * fy;
        const w11 = fx * fy;

        const c00 = (iy0 * N + ix0) * 2;
        const c10 = c00 + 2;
        const c01 = ((iy0 + 1) * N + ix0) * 2;
        const c11 = c01 + 2;

        this.particleFloatAccum[c00] += w00;
        this.particleFloatAccum[c00 + 1] += w00 * speedNorm;
        this.particleFloatAccum[c10] += w10;
        this.particleFloatAccum[c10 + 1] += w10 * speedNorm;
        this.particleFloatAccum[c01] += w01;
        this.particleFloatAccum[c01 + 1] += w01 * speedNorm;
        this.particleFloatAccum[c11] += w11;
        this.particleFloatAccum[c11 + 1] += w11 * speedNorm;
      }
    }

    const totalTexels = N * N;
    for (let t = 0; t < totalTexels; t++) {
      const fIdx = t * 2;
      const pIdx = t * 4;
      const dens = this.particleFloatAccum[fIdx];
      const kin = dens > 0.001 ? this.particleFloatAccum[fIdx + 1] / dens : 0;
      this.particleMapData[pIdx] = Math.min(255, Math.round(dens * 55));
      this.particleMapData[pIdx + 1] = Math.min(255, Math.round(kin * 255));
    }
    updateDataTexture2D(this.gl, this.particleMapTex, N, N, this.particleMapData);
  }

  public dispose(): void {
    this.disposed = true;
    if (this.rafId) cancelAnimationFrame(this.rafId);
    this.resizeObserver.disconnect();
    window.removeEventListener('pointermove', this.handlePointerMove);
    window.removeEventListener('pointerdown', this.handlePointerDown);
    window.removeEventListener('pointerup', this.handlePointerUp);
    window.removeEventListener('scroll', this.handleScroll);
    document.removeEventListener('visibilitychange', this.handleVisibilityChange);

    if (this.gl2 && this.pendingFence) {
      this.gl2.deleteSync(this.pendingFence);
      this.pendingFence = null;
    }

    this.fluidSim.dispose();
    this.cosmosPending.dispose();
    this.gl.deleteTexture(this.pinnTex);
    this.gl.deleteTexture(this.noiseTex);
    this.gl.deleteTexture(this.particleMapTex);
    this.gl.deleteTexture(this.fallbackTex);
    this.gl.deleteBuffer(this.quadBuffer);
    if (this.canvas.parentNode === this.container) {
      this.container.removeChild(this.canvas);
    }
  }
}
