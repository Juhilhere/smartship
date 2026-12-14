export type GLContext = WebGL2RenderingContext | WebGLRenderingContext;

export interface ShaderProgram {
  program: WebGLProgram;
  uniforms: Record<string, WebGLUniformLocation | null>;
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

  return { gl, isWebGL2: Boolean(gl2), quadBuffer };
}

function compileShader(gl: GLContext, type: number, source: string): WebGLShader {
  const shader = gl.createShader(type);
  if (!shader) throw new Error('Failed to allocate WebGL shader');
  gl.shaderSource(shader, source);
  gl.compileShader(shader);
  if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) {
    const info = gl.getShaderInfoLog(shader) || 'Unknown shader compile error';
    gl.deleteShader(shader);
    throw new Error(info);
  }
  return shader;
}

/**
 * Compiles a vertex/fragment program, binds attribute `aPosition` to location 0, and caches uniform locations.
 */
export function createShaderProgram(
  gl: GLContext,
  vertexSource: string,
  fragmentSource: string,
  uniformNames: readonly string[]
): ShaderProgram {
  const vs = compileShader(gl, gl.VERTEX_SHADER, vertexSource);
  const fs = compileShader(gl, gl.FRAGMENT_SHADER, fragmentSource);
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

  gl.deleteShader(vs);
  gl.deleteShader(fs);

  if (!gl.getProgramParameter(program, gl.LINK_STATUS)) {
    const info = gl.getProgramInfoLog(program) || 'Unknown shader link error';
    gl.deleteProgram(program);
    throw new Error(info);
  }

  const uniforms: Record<string, WebGLUniformLocation | null> = {};
  for (let i = 0; i < uniformNames.length; i++) {
    uniforms[uniformNames[i]] = gl.getUniformLocation(program, uniformNames[i]);
  }

  return {
    program,
    uniforms,
    dispose: () => gl.deleteProgram(program),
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
  data: Uint8Array
): WebGLTexture {
  const texture = gl.createTexture();
  if (!texture) throw new Error('Failed to allocate data texture');

  gl.bindTexture(gl.TEXTURE_2D, texture);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
  gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, width, height, 0, gl.RGBA, gl.UNSIGNED_BYTE, data);
  gl.bindTexture(gl.TEXTURE_2D, null);
  return texture;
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
