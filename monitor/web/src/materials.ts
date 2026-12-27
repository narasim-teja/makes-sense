// How the picture's layers and the model's boards are drawn: both are looked up pixel by pixel, one by
// its ink and one by its weight, so a step only sends the numbers that changed.

import * as THREE from "three";

const vertex = /* glsl */ `
  uniform vec2 uHalf;   // half its size
  uniform float uSpread; // how far past its own edge it goes on, as a share of it
  uniform float uScale;
  out vec2 vAt;    // in half sizes: -1..1 is the picture itself
  out vec2 vPlace; // in the monitor's own room, at its depth
  void main() {
    vAt = position.xy * 2.0 * (1.0 + uSpread);
    vPlace = vAt * uHalf * uScale;
    gl_Position = projectionMatrix * modelViewMatrix * vec4(vAt * uHalf * uScale, 0.0, 1.0);
  }
`;

// Each pixel of the art keeps a crisp edge at any size: a texel is one colour but for the page pixel it ends in.
const layerFragment = /* glsl */ `
  precision highp sampler2DArray;
  uniform sampler2DArray uInks;
  uniform sampler2D uColours;
  uniform float uLayer, uFade, uGate, uDepth, uSkirt, uWater;
  uniform vec2 uHalf;
  uniform vec3 uEye; // in the monitor's room
  in vec2 vAt;
  in vec2 vPlace;
  out vec4 colour;

  vec4 texel(ivec2 p) {
    ivec2 size = textureSize(uInks, 0).xy;
    // past its edge the picture goes back over itself, so that a turned head never sees the end of the sky
    p = abs(p);
    p.x = p.x >= size.x ? 2 * size.x - 1 - p.x : p.x;
    p.y = p.y >= size.y ? 2 * size.y - 1 - p.y : p.y;
    int water = int(uWater);
    if (p.y >= water && float(p.y - water) < uSkirt) p.y = water - 1;
    int ink = int(texelFetch(uInks, ivec3(p, int(uLayer)), 0).r * 255.0 + 0.5);
    return ink == 255 ? vec4(0.0) : vec4(texelFetch(uColours, ivec2(ink, 0), 0).rgb, 1.0);
  }

  void main() {
    // through the glass: only what the screen's own opening lets by, while the monitor is shut
    float t = uEye.z / (uEye.z - uDepth);
    vec2 through = mix(uEye.xy, vPlace, t);
    vec2 past = abs(through) - uHalf * uGate;
    if (max(past.x, past.y) > 0.0) discard;

    vec2 at = vec2(vAt.x * 0.5 + 0.5, 0.5 - vAt.y * 0.5) * uHalf * 2.0;
    vec2 wide = max(fwidth(at), vec2(1e-4)) * 0.7;
    vec2 low = floor(at - 0.5), f = at - 0.5 - low;
    f = clamp((f - 0.5) / wide + 0.5, 0.0, 1.0);
    ivec2 p = ivec2(low);
    colour = mix(mix(texel(p), texel(p + ivec2(1, 0)), f.x), mix(texel(p + ivec2(0, 1)), texel(p + ivec2(1, 1)), f.x), f.y) * uFade;
  }
`;

const boardFragment = /* glsl */ `
  uniform sampler2D uWeights, uLit;
  uniform vec3 uGround, uOff, uOn;
  uniform float uFade;
  uniform vec2 uHalf;
  in vec2 vAt;
  out vec4 colour;

  vec3 weight(vec2 uv) {
    vec4 w = texelFetch(uWeights, ivec2(clamp(uv, 0.0, 0.9999) * vec2(textureSize(uWeights, 0))), 0);
    if (w.a < 0.5) return uGround;
    int unit = int(w.g * 255.0 + 0.5) + 256 * int(w.b * 255.0 + 0.5);
    float lit = texelFetch(uLit, ivec2(unit, 0), 0).r;
    return mix(uOff, uOn, pow(w.r, 0.75) * (0.52 + 0.48 * lit));
  }

  void main() {
    vec2 uv = vec2(vAt.x * 0.5 + 0.5, 0.5 - vAt.y * 0.5), dx = dFdx(uv), dy = dFdy(uv);
    vec3 sum = vec3(0.0);
    for (int i = 0; i < 4; i++)
      for (int j = 0; j < 4; j++) sum += weight(uv + dx * (float(i) - 1.5) * 0.25 + dy * (float(j) - 1.5) * 0.25);
    vec2 rim = (1.0 - abs(vAt)) * uHalf; // its cut edge catches the light
    float edge = 1.0 - smoothstep(0.8, 1.6, min(rim.x, rim.y));
    colour = vec4(mix(sum / 16.0, uOn * 0.55, edge), 1.0) * uFade;
  }
`;

const flat = {
  transparent: true,
  premultipliedAlpha: true,
  depthTest: false,
  depthWrite: false,
  glslVersion: THREE.GLSL3,
} as const;

export interface LayerUniforms extends Record<string, THREE.IUniform> {
  uSpread: THREE.IUniform<number>;
  uScale: THREE.IUniform<number>;
  uFade: THREE.IUniform<number>;
  uDepth: THREE.IUniform<number>;
  /** Rows the far shore goes on below the water, which hides them: a head held higher would see under it. */
  uSkirt: THREE.IUniform<number>;
}

/** What every layer shares: the frame's inks and colours, where the eye is, how wide the opening it looks through. */
export interface Shared {
  uInks: THREE.IUniform<THREE.DataArrayTexture>;
  uColours: THREE.IUniform<THREE.DataTexture>;
  uEye: THREE.IUniform<THREE.Vector3>;
  uGate: THREE.IUniform<number>;
  uHalf: THREE.IUniform<THREE.Vector2>;
  /** The row the far water begins at. */
  uWater: THREE.IUniform<number>;
}

export function layerMaterial(shared: Shared, layer: number): THREE.ShaderMaterial & { uniforms: LayerUniforms } {
  const uniforms: LayerUniforms = {
    ...shared,
    uLayer: { value: layer },
    uSpread: { value: 0 },
    uScale: { value: 1 },
    uFade: { value: 1 },
    uDepth: { value: 0 },
    uSkirt: { value: 0 },
  };
  return new THREE.ShaderMaterial({
    ...flat,
    uniforms,
    vertexShader: vertex,
    fragmentShader: layerFragment,
  }) as THREE.ShaderMaterial & { uniforms: LayerUniforms };
}

export function boardMaterial(
  weights: THREE.DataTexture,
  lit: THREE.DataTexture,
  half: THREE.Vector2,
  colours: { ground: THREE.Color; off: THREE.Color; on: THREE.Color },
): THREE.ShaderMaterial {
  return new THREE.ShaderMaterial({
    ...flat,
    uniforms: {
      uHalf: { value: half },
      uSpread: { value: 0 },
      uScale: { value: 1 },
      uFade: { value: 1 },
      uWeights: { value: weights },
      uLit: { value: lit },
      uGround: { value: colours.ground },
      uOff: { value: colours.off },
      uOn: { value: colours.on },
    },
    vertexShader: vertex,
    fragmentShader: boardFragment,
  });
}
