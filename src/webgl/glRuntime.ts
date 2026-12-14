export type GLContext = WebGL2RenderingContext | WebGLRenderingContext;

export interface ParallelCompileExt {
  COMPLETION_STATUS_KHR: number;
}

export interface ShaderProgram {
  program: WebGLProgram;
  uniforms: Record<string, WebGLUniformLocation | null>;
  dispose: () => void;
}

export interface PendingShaderProgram {
  pollReady: () => ShaderProgram | null;
  dispose: () => void;
}

export interface RenderTarget {
  fbo: WebGLFramebuffer;
  texture: WebGLTexture;
  width: number;
  height: number;
  dispose: () => void;
}

const FULLSCREEN_TRIANGLE = new Float32Array([-1, -1, 3, -1, -1, 3]);

/**
 * Creates a minimal fullscreen-quad WebGL2 (or WebGL1 fallback) context and shared geometry VBO.
 */
export function createGLContext(canvas: HTMLCanvasElement): {
  gl: GLContext;
  isWebGL2: boolean;
  quadBuffer: WebGLBuffer;
  parallelExt: ParallelCompileExt | null;
} {
  const attrs: WebGLContextAttributes = {
    alpha: false,
    antialias: false,
    depth: false,
    stencil: false,
    powerPreference: 'high-performance',
  };

  const gl2 = canvas.getContext('webgl2', attrs);
  const gl: GLContext | null = gl2 ?? canvas.getContext('webgl', attrs);
  if (!gl) {
    throw new Error('WebGL context unavailable');
  }

  const quadBuffer = gl.createBuffer();
  if (!quadBuffer) {
    throw new Error('Failed to allocate fullscreen geometry buffer');
  }

  gl.bindBuffer(gl.ARRAY_BUFFER, quadBuffer);
  gl.bufferData(gl.ARRAY_BUFFER, FULLSCREEN_TRIANGLE, gl.STATIC_DRAW);
  gl.disable(gl.DEPTH_TEST);
  gl.disable(gl.CULL_FACE);
  gl.disable(gl.BLEND);

  const parallelExt = gl.getExtension('KHR_parallel_shader_compile') as ParallelCompileExt | null;

  return { gl, isWebGL2: Boolean(gl2), quadBuffer, parallelExt };
}

function startCompileShader(gl: GLContext, type: number, source: string): WebGLShader {
  const shader = gl.createShader(type);
  if (!shader) throw new Error('Failed to allocate WebGL shader');
  gl.shaderSource(shader, source);
  gl.compileShader(shader);
  return shader;
}

/**
 * Starts compiling & linking a WebGL program without blocking the main thread when
 * `KHR_parallel_shader_compile` is supported.
 */
export function startShaderProgram(
  gl: GLContext,
  vertexSource: string,
  fragmentSource: string,
  uniformNames: readonly string[],
  parallelExt: ParallelCompileExt | null
): PendingShaderProgram {
  const vs = startCompileShader(gl, gl.VERTEX_SHADER, vertexSource);
  const fs = startCompileShader(gl, gl.FRAGMENT_SHADER, fragmentSource);
  const program = gl.createProgram();
  if (!program) {
    gl.deleteShader(vs);
    gl.deleteShader(fs);
    throw new Error('Failed to allocate WebGL program');
  }

  gl.attachShader(program, vs);
  gl.attachShader(program, fs);
  gl.bindAttribLocation(program, 0, 'aPosition');
  gl.linkProgram(program);

  let finalized: ShaderProgram | null = null;
  let cleanedShaders = false;
  let disposed = false;

  const cleanupShaders = () => {
    if (cleanedShaders) return;
    cleanedShaders = true;
    gl.deleteShader(vs);
    gl.deleteShader(fs);
  };

  const pollReady = (): ShaderProgram | null => {
    if (disposed) return null;
    if (finalized) return finalized;

    if (parallelExt && !gl.getProgramParameter(program, parallelExt.COMPLETION_STATUS_KHR)) {
      return null;
    }

    const linked = gl.getProgramParameter(program, gl.LINK_STATUS);
    if (!linked) {
      const vsErr = !gl.getShaderParameter(vs, gl.COMPILE_STATUS) ? gl.getShaderInfoLog(vs) : '';
      const fsErr = !gl.getShaderParameter(fs, gl.COMPILE_STATUS) ? gl.getShaderInfoLog(fs) : '';
      const progErr = gl.getProgramInfoLog(program) || '';
      cleanupShaders();
      gl.deleteProgram(program);
      throw new Error(fsErr || vsErr || progErr || 'Shader link failed');
    }

    cleanupShaders();
    const uniforms: Record<string, WebGLUniformLocation | null> = {};
    for (let i = 0; i < uniformNames.length; i++) {
      uniforms[uniformNames[i]] = gl.getUniformLocation(program, uniformNames[i]);
    }

    finalized = {
      program,
      uniforms,
      dispose: () => {
        if (disposed) return;
        disposed = true;
        gl.deleteProgram(program);
      },
    };
    return finalized;
  };

  return {
    pollReady,
    dispose: () => {
      if (disposed) return;
      disposed = true;
      cleanupShaders();
      gl.deleteProgram(program);
    },
  };
}

/**
 * Allocates an RGBA16F render target on WebGL2, verifying framebuffer completeness before returning.
 */
export function createHalfFloatTarget(
  gl: WebGL2RenderingContext,
  width: number,
  height: number,
  linearFilter: boolean
): RenderTarget | null {
  const texture = gl.createTexture();
  const fbo = gl.createFramebuffer();
  if (!texture || !fbo) {
    if (texture) gl.deleteTexture(texture);
    if (fbo) gl.deleteFramebuffer(fbo);
    return null;
  }

  const filter = linearFilter ? gl.LINEAR : gl.NEAREST;
  gl.bindTexture(gl.TEXTURE_2D, texture);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, filter);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, filter);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
  gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA16F, width, height, 0, gl.RGBA, gl.HALF_FLOAT, null);

  gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
  gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, texture, 0);

  const complete = gl.checkFramebufferStatus(gl.FRAMEBUFFER) === gl.FRAMEBUFFER_COMPLETE;
  gl.bindFramebuffer(gl.FRAMEBUFFER, null);
  gl.bindTexture(gl.TEXTURE_2D, null);

  if (!complete) {
    gl.deleteFramebuffer(fbo);
    gl.deleteTexture(texture);
    return null;
  }

  return {
    fbo,
    texture,
    width,
    height,
    dispose: () => {
      gl.deleteFramebuffer(fbo);
      gl.deleteTexture(texture);
    },
  };
}

export function createDataTexture2D(
  gl: GLContext,
  width: number,
  height: number,
  data: Uint8Array,
  repeat = false
): WebGLTexture {
  const texture = gl.createTexture();
  if (!texture) throw new Error('Failed to allocate data texture');

  const wrap = repeat ? gl.REPEAT : gl.CLAMP_TO_EDGE;
  gl.bindTexture(gl.TEXTURE_2D, texture);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, wrap);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, wrap);
  gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, width, height, 0, gl.RGBA, gl.UNSIGNED_BYTE, data);
  gl.bindTexture(gl.TEXTURE_2D, null);
  return texture;
}

/**
 * Generates a tileable multi-frequency periodic smooth noise RGBA8 texture for fast GPU fbm lookups.
 */
export function createPeriodicNoiseTexture(gl: GLContext, size = 128): WebGLTexture {
  const data = new Uint8Array(size * size * 4);

  const makeChannel = (period: number, seedOffset: number, channel: number) => {
    const grid = new Float32Array(period * period);
    for (let i = 0; i < grid.length; i++) {
      const s = Math.sin((i + seedOffset) * 12.9898 + 78.233) * 43758.5453;
      grid[i] = s - Math.floor(s);
    }

    for (let y = 0; y < size; y++) {
      const gy = (y / size) * period;
      const y0 = Math.floor(gy) % period;
      const y1 = (y0 + 1) % period;
      const fy = gy - Math.floor(gy);
      const sy = fy * fy * (3 - 2 * fy);

      for (let x = 0; x < size; x++) {
        const gx = (x / size) * period;
        const x0 = Math.floor(gx) % period;
        const x1 = (x0 + 1) % period;
        const fx = gx - Math.floor(gx);
        const sx = fx * fx * (3 - 2 * fx);

        const v00 = grid[y0 * period + x0];
        const v10 = grid[y0 * period + x1];
        const v01 = grid[y1 * period + x0];
        const v11 = grid[y1 * period + x1];

        const a = v00 + (v10 - v00) * sx;
        const b = v01 + (v11 - v01) * sx;
        data[(y * size + x) * 4 + channel] = Math.round((a + (b - a) * sy) * 255);
      }
    }
  };

  makeChannel(16, 17, 0);
  makeChannel(32, 131, 1);
  makeChannel(48, 293, 2);
  for (let i = 3; i < data.length; i += 4) data[i] = 255;

  return createDataTexture2D(gl, size, size, data, true);
}

export function updateDataTexture2D(
  gl: GLContext,
  texture: WebGLTexture,
  width: number,
  height: number,
  data: Uint8Array
): void {
  gl.activeTexture(gl.TEXTURE0);
  gl.bindTexture(gl.TEXTURE_2D, texture);
  gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, width, height, gl.RGBA, gl.UNSIGNED_BYTE, data);
}

export function bindTextureUnit(
  gl: GLContext,
  unit: number,
  texture: WebGLTexture,
  location: WebGLUniformLocation | null
): void {
  gl.activeTexture(gl.TEXTURE0 + unit);
  gl.bindTexture(gl.TEXTURE_2D, texture);
  if (location !== null) gl.uniform1i(location, unit);
}

export function drawFullscreenQuad(
  gl: GLContext,
  quadBuffer: WebGLBuffer,
  target: RenderTarget | null,
  viewportWidth: number,
  viewportHeight: number
): void {
  gl.bindFramebuffer(gl.FRAMEBUFFER, target ? target.fbo : null);
  gl.viewport(0, 0, target ? target.width : viewportWidth, target ? target.height : viewportHeight);
  gl.bindBuffer(gl.ARRAY_BUFFER, quadBuffer);
  gl.enableVertexAttribArray(0);
  gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);
  gl.drawArrays(gl.TRIANGLES, 0, 3);
}
