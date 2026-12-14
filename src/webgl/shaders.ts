export const FLUID_COSMOS_VS = /* glsl */ `
attribute vec2 aPosition;
varying vec2 vUv;
void main() {
  vUv = aPosition * 0.5 + 0.5;
  gl_Position = vec4(aPosition, 0.0, 1.0);
}
`;

/**
 * Lightweight Physics-Governed General Relativistic Kerr-Schwarzschild Raymarcher:
 * - Integrates null geodesics via 68-step adaptive Symplectic Velocity-Verlet:
 *     d^2x/dlambda^2 = -(3/2) r_s h^2 x / r^5 + (a_* r_s^2 / r^3)(s_hat x dir)
 * - Uses hardware-filtered periodic noise (`uNoiseTex`) instead of nested procedural 3D hash loops
 *   so Windows D3D11/ANGLE compilation and per-frame GPU shading stay lightweight.
 * - Couples `uFluidDye`/`uFluidVel` (Navier-Stokes FBO), `uPinnField` (PINN curl field),
 *   and `uParticleMap` (RK4 Kerr-Geodesic particles) in 3D disk coordinates.
 */
export const FLUID_COSMOS_FS = /* glsl */ `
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

  for (int i = 0; i < 72; i++) {
    float r = length(pos);
    if (r < rHorizon * 1.01) {
      captured = true;
      break;
    }
    if ((r > 24.0 && dot(pos, dir) > 0.0) || transmittance < 0.025) {
      break;
    }

    vec3 dPos = diskWorldToLocal * pos;
    float absDiskY = abs(dPos.y);
    float diskR = length(dPos.xz);

    float stepBase = clamp(r * 0.098, 0.032, 0.60);
    float diskYNorm = absDiskY / 0.42;
    float diskZone = exp(-diskYNorm * diskYNorm) * (1.0 - smoothstep(rOuter * 0.85, rOuter * 1.32, diskR));
    float diskStep = clamp(absDiskY * 0.22 + 0.025, 0.025, stepBase);
    float dt = mix(stepBase, diskStep, diskZone);

    vec3 a0 = geodesicAccel(pos, dir, rs, h2, rHorizon, spinAxis, uKerrSpin);
    vec3 nextPos = pos + dir * dt + 0.5 * a0 * dt * dt;
    vec3 a1 = geodesicAccel(nextPos, dir, rs, h2, rHorizon, spinAxis, uKerrSpin);
    vec3 nextDir = normalize(dir + 0.5 * (a0 + a1) * dt);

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
      vec3 midPos = 0.5 * (pos + nextPos);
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
`;
