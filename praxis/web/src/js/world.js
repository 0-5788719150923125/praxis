/**
 * The enclave's world: the cache of support vectors (praxis/fast_weights/hinge_weights/cache.py)
 * as a planet seen from inside. The ground curves up and over on every side, and
 * the enclave burns at the center.
 *
 * What is measured:
 *   - Place. Each set sits where its meaning falls on the top three principal
 *     axes of them all, so neighbors mean similar things.
 *   - Land. Ground rises out of the sea where vectors are stored. Open water is
 *     meaning the cache holds nothing about.
 *   - Height. A set's price: how much the loss would rise without it.
 *   - Color. The kind of text its vectors came from: letters are green, digits
 *     gold, white space pale, everything else violet.
 *   - Light. A settlement's glow, and its ray from the core, is how much the last
 *     batch read it.
 *   - Constellations. Every stored vector is a star, joined to its set.
 *   - Craters. Sets that were ejected, freshest deepest.
 *
 * What is not: the grain of the rock, the waves, and the drift of the view.
 *
 * Raw WebGL, no library. The terrain is rebuilt on the CPU when a payload arrives
 * and eased from the old one in the vertex shader.
 */

const SUBDIVISIONS = 6;      // 40,962 vertices
const RELIEF = 0.30;         // height of the dearest set, in radii
const EASE_MS = 2600;
// The machine drawing this is often the one training the model.
const FRAME_MS = 1000 / 30;
const MAX_PIXELS = 900 * 600;
const FOV = 74 * Math.PI / 180;

const BIOMES = [
    [0.20, 0.47, 0.24],      // letters
    [0.80, 0.58, 0.20],      // digits
    [0.74, 0.72, 0.62],      // white space
    [0.47, 0.31, 0.66],      // the rest
];

// --------------------------------------------------------------------- geometry

let _sphere = null;

function sphere() {
    if (_sphere) return _sphere;
    const p = (1 + Math.sqrt(5)) / 2;
    let verts = [
        [-1, p, 0], [1, p, 0], [-1, -p, 0], [1, -p, 0], [0, -1, p], [0, 1, p],
        [0, -1, -p], [0, 1, -p], [p, 0, -1], [p, 0, 1], [-p, 0, -1], [-p, 0, 1],
    ].map(unit);
    let faces = [
        [0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11], [1, 5, 9], [5, 11, 4],
        [11, 10, 2], [10, 7, 6], [7, 1, 8], [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8],
        [3, 8, 9], [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1],
    ];
    for (let s = 0; s < SUBDIVISIONS; s++) {
        const mids = new Map();
        const mid = (a, b) => {
            const key = a < b ? a * 65536 + b : b * 65536 + a;
            let m = mids.get(key);
            if (m === undefined) {
                const u = verts[a], v = verts[b];
                m = verts.push(unit([u[0] + v[0], u[1] + v[1], u[2] + v[2]])) - 1;
                mids.set(key, m);
            }
            return m;
        };
        const next = [];
        for (const [a, b, c] of faces) {
            const ab = mid(a, b), bc = mid(b, c), ca = mid(c, a);
            next.push([a, ab, ca], [b, bc, ab], [c, ca, bc], [ab, bc, ca]);
        }
        faces = next;
    }
    _sphere = { verts: new Float32Array(verts.flat()), faces: new Uint16Array(faces.flat()) };
    return _sphere;
}

function unit(v) {
    const n = Math.hypot(v[0], v[1], v[2]) || 1;
    return [v[0] / n, v[1] / n, v[2] / n];
}

function hash3(x, y, z) {
    let h = Math.imul(x, 374761393) + Math.imul(y, 668265263) + Math.imul(z, 2147483647 ^ 0x5bd1e995);
    h = Math.imul(h ^ (h >>> 13), 1274126177);
    return ((h ^ (h >>> 16)) >>> 0) / 4294967296;
}

function noise3(x, y, z) {
    const xi = Math.floor(x), yi = Math.floor(y), zi = Math.floor(z);
    const s = (t) => t * t * (3 - 2 * t);
    const u = s(x - xi), v = s(y - yi), w = s(z - zi);
    let out = 0;
    for (let i = 0; i < 8; i++) {
        const a = i & 1, b = (i >> 1) & 1, c = i >> 2;
        out += hash3(xi + a, yi + b, zi + c)
            * (a ? u : 1 - u) * (b ? v : 1 - v) * (c ? w : 1 - w);
    }
    return out;
}

function rock(x, y, z) {
    let sum = 0, amp = 0.5, f = 4.5;
    for (let o = 0; o < 4; o++) {
        sum += amp * (1 - Math.abs(2 * noise3(x * f + 31 * o, y * f, z * f) - 1));
        amp *= 0.5; f *= 2.1;
    }
    return sum;      // about 0.3 .. 0.9, ridged
}

const smooth = (a, b, x) => {
    const t = Math.max(0, Math.min(1, (x - a) / (b - a)));
    return t * t * (3 - 2 * t);
};

/** Height (radii toward the center, sea at 0) and color of every vertex. */
function terrain(data) {
    const { verts } = sphere();
    const n = verts.length / 3;
    const height = new Float32Array(n), color = new Float32Array(n * 3);
    const sets = data.sets || [];
    const top = Math.max(1e-12, ...sets.map(s => Math.abs(s.price)));
    const places = sets.map(s => ({
        at: s.at, price: s.price / top,
        mass: 0.45 + 0.55 * Math.min(1, s.members.length / 24),
        biome: [0, 1, 2].map(c => s.kinds.reduce((a, k, i) => a + k * BIOMES[i][c], 0)),
    }));
    const craters = (data.ejected || []).map((e, i, all) => ({
        at: e.at, depth: 0.25 + 0.75 * (i + 1) / all.length,
    }));
    for (let v = 0; v < n; v++) {
        const x = verts[3 * v], y = verts[3 * v + 1], z = verts[3 * v + 2];
        let land = 0, price = 0, total = 1e-6, r = 0, g = 0, b = 0;
        for (const s of places) {
            const near = x * s.at[0] + y * s.at[1] + z * s.at[2] - 1;
            if (near < -0.32) continue;
            const wide = Math.exp(26 * near) * s.mass;
            land = 1 - (1 - land) * (1 - 0.85 * wide);
            // The strongest claim on a place holds it; neighbors do not pile up.
            const claim = s.price * Math.exp(95 * near);
            if (Math.abs(claim) > Math.abs(price)) price = claim;
            total += wide;
            r += wide * s.biome[0]; g += wide * s.biome[1]; b += wide * s.biome[2];
        }
        const grain = rock(x, y, z);
        let h = -0.035 + 0.085 * smooth(0.16, 0.62, land + 0.28 * (grain - 0.55));
        const up = Math.max(0, Math.min(1.2, price));
        h += RELIEF * up * (0.25 + 1.15 * grain * grain) * smooth(0.1, 0.5, land);
        if (price < 0) h += 0.07 * Math.max(-1, price);      // a set that does harm sinks
        h += 0.055 * (grain - 0.55) * smooth(0.2, 0.7, land);
        for (const c of craters) {
            const near = x * c.at[0] + y * c.at[1] + z * c.at[2];
            if (near < 0.985) continue;
            const d = Math.acos(Math.min(1, near)) / 0.085;
            const bowl = d < 1 ? -(1 - d * d) : 0;
            h += c.depth * (0.045 * bowl + 0.026 * Math.exp(-((d - 1) ** 2) / 0.03));
        }
        height[v] = h;
        const high = smooth(0.13, 0.21, h + 0.07 * (grain - 0.5));
        const beach = 1 - smooth(0.002, 0.018, h);
        const shade = 0.72 + 0.5 * (grain - 0.4);
        const bare = 0.75 * smooth(0.06, 0.14, h);      // rock shows above the green
        const stone = [0.40, 0.37, 0.35];
        const base = [r / total, g / total, b / total]
            .map((q, i) => (q * (1 - bare) + stone[i] * bare) * shade);
        const sand = [0.66, 0.58, 0.42], snow = [0.93, 0.95, 1.0];
        for (let c = 0; c < 3; c++) {
            let q = base[c] * (1 - beach) + sand[c] * beach;
            q = q * (1 - high) + snow[c] * high;
            color[3 * v + c] = q;
        }
    }
    return { height, color };
}

/** Radii from the center to the ground under a direction, by nearest vertex. */
function groundUnder(at, height) {
    const { verts } = sphere();
    let best = -2, where = 0;
    for (let v = 0; v < height.length; v++) {
        const d = verts[3 * v] * at[0] + verts[3 * v + 1] * at[1] + verts[3 * v + 2] * at[2];
        if (d > best) { best = d; where = v; }
    }
    return 1 - Math.max(0, height[where]);
}

// ---------------------------------------------------------------------- shaders

const GROUND_VS = `
attribute vec3 dir; attribute float h0, h1; attribute vec3 c0, c1, n0, n1;
uniform mat4 view; uniform float ease;
varying vec3 vPos, vNormal, vColor; varying float vHeight;
void main() {
    float h = mix(h0, h1, ease);
    vHeight = h;
    vPos = dir * (1.0 - h);
    vNormal = mix(n0, n1, ease);
    vColor = mix(c0, c1, ease);
    gl_Position = view * vec4(vPos, 1.0);
}`;

const NOISE = `
precision highp float;
float hash(vec3 p) {
    p = fract(p * 0.3183099 + vec3(0.71, 0.113, 0.419));
    p *= 17.0;
    return fract(p.x * p.y * p.z * (p.x + p.y + p.z));
}
float noise(vec3 x) {
    vec3 i = floor(x), f = fract(x);
    f = f * f * (3.0 - 2.0 * f);
    return mix(mix(mix(hash(i), hash(i + vec3(1, 0, 0)), f.x),
                   mix(hash(i + vec3(0, 1, 0)), hash(i + vec3(1, 1, 0)), f.x), f.y),
               mix(mix(hash(i + vec3(0, 0, 1)), hash(i + vec3(1, 0, 1)), f.x),
                   mix(hash(i + vec3(0, 1, 1)), hash(i + vec3(1, 1, 1)), f.x), f.y), f.z);
}`;

const GROUND_FS = `
${NOISE}
varying vec3 vPos, vNormal, vColor; varying float vHeight;
uniform vec3 eye, moon, core; uniform float time;
void main() {
    vec3 n = normalize(vNormal);
    // Rock finer than the mesh: the slope of a noise field tilts the normal.
    float far = length(eye - vPos);
    float close = exp(-0.9 * far);
    vec3 q = vPos * 46.0;
    float g0 = noise(q) + 0.5 * noise(q * 2.3);
    vec3 grain = vec3(noise(q + vec3(0.3, 0.0, 0.0)), noise(q + vec3(0.0, 0.3, 0.0)),
        noise(q + vec3(0.0, 0.0, 0.3))) - noise(q);
    n = normalize(n - (0.5 + 1.3 * close) * grain);
    vec3 ground = vColor * (0.72 + 0.38 * g0);
    vec3 toCore = normalize(-vPos);
    vec3 toMoon = normalize(moon - vPos);
    vec3 toEye = normalize(eye - vPos);
    float glow = max(dot(n, toCore), 0.0);
    float side = max(dot(n, toMoon), 0.0);
    vec3 lit = ground * (vec3(0.16, 0.19, 0.26) + 0.62 * pow(glow, 2.0) * core
        + 0.80 * side * vec3(1.0, 0.93, 0.82));
    lit = mix(lit, vec3(0.10, 0.16, 0.27), 1.0 - exp(-0.16 * far * far));
    gl_FragColor = vec4(lit, 1.0);
}`;

const SEA_VS = `
attribute vec3 dir; uniform mat4 view; varying vec3 vPos;
void main() { vPos = dir; gl_Position = view * vec4(dir, 1.0); }`;

const SEA_FS = `${NOISE}
varying vec3 vPos; uniform vec3 eye, moon, core; uniform float time;
float swell(vec3 p) {
    return noise(p * 21.0 + 0.25 * time) + 0.5 * noise(p.yzx * 47.0 - 0.35 * time)
        + 0.25 * noise(p.zxy * 101.0 + 0.5 * time);
}
void main() {
    vec3 n = normalize(-vPos);
    float far = length(eye - vPos), e = 0.004, s0 = swell(vPos);
    vec3 slope = vec3(swell(vPos + vec3(e, 0.0, 0.0)), swell(vPos + vec3(0.0, e, 0.0)),
        swell(vPos + vec3(0.0, 0.0, e))) - s0;
    n = normalize(n - (0.9 * exp(-0.5 * far)) * slope);
    vec3 toEye = normalize(eye - vPos);
    vec3 a = normalize(normalize(moon - vPos) + toEye);
    vec3 b = normalize(normalize(-vPos) + toEye);
    float glint = pow(max(dot(n, a), 0.0), 260.0);
    float shine = pow(max(dot(n, b), 0.0), 120.0);
    float rim = pow(1.0 - max(dot(n, toEye), 0.0), 3.0);
    float depth = noise(vPos * 5.0);
    vec3 c = mix(vec3(0.010, 0.060, 0.130), vec3(0.018, 0.125, 0.190), depth)
        + 0.30 * rim * vec3(0.25, 0.45, 0.65)
        + 0.55 * glint * vec3(1.0, 0.94, 0.84) + 0.30 * shine * core;
    c = mix(c, vec3(0.08, 0.14, 0.25), 1.0 - exp(-0.13 * far * far));
    gl_FragColor = vec4(c, 0.94);
}`;

const SPARK_VS = `
attribute vec3 pos; attribute vec4 tint; attribute float size;
uniform mat4 view; uniform float scale;
varying vec4 vTint;
void main() {
    gl_Position = view * vec4(pos, 1.0);
    gl_PointSize = clamp(size * scale / max(gl_Position.w, 0.05), 1.0, 480.0);
    vTint = tint;
}`;

const SPARK_FS = `
precision mediump float; varying vec4 vTint;
void main() {
    float d = length(gl_PointCoord - 0.5) * 2.0;
    float a = exp(-5.5 * d * d) + 0.9 * exp(-60.0 * d * d);
    gl_FragColor = vec4(vTint.rgb, 1.0) * a * vTint.a * step(d, 1.0);
}`;

const LINE_VS = `
attribute vec3 pos; attribute vec4 tint; uniform mat4 view; varying vec4 vTint;
void main() { gl_Position = view * vec4(pos, 1.0); vTint = tint; }`;

const LINE_FS = `
precision mediump float; varying vec4 vTint;
void main() { gl_FragColor = vec4(vTint.rgb * vTint.a, vTint.a); }`;

function program(gl, vs, fs) {
    const p = gl.createProgram();
    for (const [type, src] of [[gl.VERTEX_SHADER, vs], [gl.FRAGMENT_SHADER, fs]]) {
        const s = gl.createShader(type);
        gl.shaderSource(s, src);
        gl.compileShader(s);
        if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s));
        gl.attachShader(p, s);
    }
    gl.linkProgram(p);
    if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(p));
    const at = {}, un = {};
    for (let i = 0; i < gl.getProgramParameter(p, gl.ACTIVE_ATTRIBUTES); i++) {
        const { name } = gl.getActiveAttrib(p, i);
        at[name] = gl.getAttribLocation(p, name);
    }
    for (let i = 0; i < gl.getProgramParameter(p, gl.ACTIVE_UNIFORMS); i++) {
        const { name } = gl.getActiveUniform(p, i);
        un[name] = gl.getUniformLocation(p, name);
    }
    return { p, at, un };
}

// ------------------------------------------------------------------------ camera

/** Projection times view for an eye looking along (yaw, pitch); column-major. */
function camera(eye, yaw, pitch, aspect) {
    const cp = Math.cos(pitch), f = [cp * Math.sin(yaw), Math.sin(pitch), cp * Math.cos(yaw)];
    const r = unit([f[2], 0, -f[0]]);
    const u = [f[1] * r[2] - f[2] * r[1], f[2] * r[0] - f[0] * r[2], f[0] * r[1] - f[1] * r[0]];
    // Narrow screens keep the horizontal view; wide ones the vertical.
    const t = Math.tan(FOV / 2), sy = aspect < 1 ? aspect / t : 1 / t, sx = sy / aspect;
    const near = 0.02, far = 4, a = (far + near) / (far - near), b = -2 * far * near / (far - near);
    const dot = (v) => v[0] * eye[0] + v[1] * eye[1] + v[2] * eye[2];
    return {
        matrix: new Float32Array([
            sx * r[0], sy * u[0], a * f[0], f[0],
            sx * r[1], sy * u[1], a * f[1], f[1],
            sx * r[2], sy * u[2], a * f[2], f[2],
            -sx * dot(r), -sy * dot(u), -a * dot(f) + b, -dot(f),
        ]),
        ray: (nx, ny) => unit([0, 1, 2].map(i => f[i] + r[i] * nx / sx + u[i] * ny / sy)),
    };
}

// ------------------------------------------------------------------------- world

// The view survives a card being rebuilt around a new canvas.
const gaze = { yaw: 0.6, pitch: -0.18, spunAt: 0 };

class World {
    constructor(canvas, parked) {
        this.canvas = canvas;
        this.parked = parked;
        const gl = canvas.getContext('webgl', { antialias: true, alpha: false });
        if (!gl) throw new Error('WebGL is not available');
        this.gl = gl;
        this.ground = program(gl, GROUND_VS, GROUND_FS);
        this.sea = program(gl, SEA_VS, SEA_FS);
        this.sparks = program(gl, SPARK_VS, SPARK_FS);
        this.lines = program(gl, LINE_VS, LINE_FS);
        const { verts, faces } = sphere();
        this.count = faces.length;
        this.buffers = {
            dir: this.fill(gl.ARRAY_BUFFER, verts),
            faces: this.fill(gl.ELEMENT_ARRAY_BUFFER, faces),
        };
        this.shown = null;
        this.label = document.createElement('div');
        this.label.className = 'world-label';
        this.note = document.createElement('div');
        this.note.className = 'world-note';
        canvas.parentElement.append(this.label, this.note);
        this.listen();
    }

    fill(target, array, buffer) {
        const gl = this.gl, b = buffer || gl.createBuffer();
        gl.bindBuffer(target, b);
        gl.bufferData(target, array, gl.DYNAMIC_DRAW);
        return b;
    }

    normals(height) {
        const { verts, faces } = sphere();
        const out = new Float32Array(verts.length);
        const at = (i, c) => verts[3 * i + c] * (1 - height[i]);
        for (let k = 0; k < faces.length; k += 3) {
            const a = faces[k], b = faces[k + 1], c = faces[k + 2];
            const ux = at(b, 0) - at(a, 0), uy = at(b, 1) - at(a, 1), uz = at(b, 2) - at(a, 2);
            const vx = at(c, 0) - at(a, 0), vy = at(c, 1) - at(a, 1), vz = at(c, 2) - at(a, 2);
            // Wound outward, so the negative faces the center.
            const n = [uz * vy - uy * vz, ux * vz - uz * vx, uy * vx - ux * vy];
            for (const i of [a, b, c]) for (let q = 0; q < 3; q++) out[3 * i + q] += n[q];
        }
        return out;
    }

    /** Take a new payload; the ground eases from what is on screen now. */
    update(data) {
        if (data === this.data) return;
        const next = terrain(data);
        next.normal = this.normals(next.height);
        const before = this.shown || {
            height: new Float32Array(next.height.length).fill(-0.04),
            color: next.color, normal: next.normal,
        };
        const gl = this.gl, B = this.buffers;
        for (const [name, array] of [
            ['h0', before.height], ['h1', next.height], ['c0', before.color],
            ['c1', next.color], ['n0', before.normal], ['n1', next.normal],
        ]) B[name] = this.fill(gl.ARRAY_BUFFER, array, B[name]);
        this.shown = next;
        this.data = data;
        this.since = performance.now();
        this.furnish(data, next.height);
        const p = data.patterns || {};
        const n = (v) => v === undefined ? '-' : v >= 100 ? Math.round(v) : v.toFixed(1);
        this.label.innerHTML =
            `<b>${n(p.sets)}</b> patterns across ${data.sets.length} of ${data.capacity} sets<br>`
            + `${n(p.told_apart)} told apart, ${n(p.stored)} stored<br>`
            + `${(data.admitted - data.sets.length).toLocaleString()} ejected so far`;
    }

    /** Stars, constellation lines, settlements and rays. */
    furnish(data, height) {
        const points = [], segments = [];
        const most = Math.max(1e-9, ...data.sets.map(s => s.use));
        this.places = data.sets.map(s => {
            const floor = groundUnder(s.at, height);
            const r = floor - 0.07;
            const hub = s.at.map(v => v * r);
            const read = s.use / most;
            const tint = [0, 1, 2].map(c => 0.35 + 0.65 * Math.min(1,
                1.7 * s.kinds.reduce((a, k, i) => a + k * BIOMES[i][c], 0)));
            points.push([...s.at.map(v => v * (floor - 0.008)), 1.0, 0.72, 0.38, 0.10 + 0.55 * read, 0.035 + 0.055 * read]);
            points.push([...hub, ...tint, 0.70, 0.030]);
            if (read > 0.04) segments.push(
                [0, 0, 0, 1.0, 0.80, 0.50, 0.42 * read], [...hub, 1.0, 0.80, 0.50, 0.10 * read]);
            for (const m of s.members) {
                // A member keeps its direction, pulled halfway in so a set reads as one.
                const d = unit(s.at.map((v, c) => 0.55 * v + 0.45 * m[c])).map(v => v * (r - 0.02));
                points.push([...d, ...tint, 0.50, 0.012]);
                segments.push([...hub, ...tint, 0.15], [...d, ...tint, 0.05]);
            }
            return { set: s, hub };
        });
        points.push([0, 0, 0, 1.0, 0.83, 0.58, 0.85, 0.20], [0, 0, 0, 1.0, 0.86, 0.66, 0.16, 0.85]);
        this.points = points.length;
        this.segments = segments.length;
        const gl = this.gl, B = this.buffers;
        B.points = this.fill(gl.ARRAY_BUFFER, new Float32Array(points.flat()), B.points);
        B.segments = this.fill(gl.ARRAY_BUFFER, new Float32Array(segments.flat()), B.segments);
    }

    listen() {
        const c = this.canvas;
        let held = null;
        c.style.cursor = 'grab';
        c.addEventListener('pointerdown', (e) => {
            if (e.pointerType !== 'mouse' || e.button !== 0) return;   // a finger moves the deck
            e.stopPropagation();
            held = [e.clientX, e.clientY];
            c.setPointerCapture(e.pointerId);
            c.style.cursor = 'grabbing';
        });
        c.addEventListener('mousedown', (e) => e.stopPropagation());
        c.addEventListener('pointermove', (e) => {
            const box = c.getBoundingClientRect();
            this.pointer = [
                2 * (e.clientX - box.left) / box.width - 1,
                1 - 2 * (e.clientY - box.top) / box.height,
            ];
            if (!held) return;
            e.stopPropagation();
            const turn = FOV / box.height;
            gaze.yaw -= (e.clientX - held[0]) * turn;
            gaze.pitch = Math.max(-1.3, Math.min(1.3, gaze.pitch + (e.clientY - held[1]) * turn));
            held = [e.clientX, e.clientY];
        });
        const drop = () => { held = null; c.style.cursor = 'grab'; };
        c.addEventListener('pointerup', drop);
        c.addEventListener('pointercancel', drop);
        c.addEventListener('pointerleave', () => { this.pointer = null; });
    }

    bind(prog, buffer, layout, stride = 0) {
        const gl = this.gl;
        gl.bindBuffer(gl.ARRAY_BUFFER, buffer);
        for (const [name, size, offset] of layout) {
            const at = prog.at[name];
            if (at === undefined) continue;
            gl.enableVertexAttribArray(at);
            gl.vertexAttribPointer(at, size, gl.FLOAT, false, 4 * stride, 4 * offset);
        }
    }

    use(prog, view, t) {
        const gl = this.gl;
        for (let i = 0; i < 8; i++) gl.disableVertexAttribArray(i);
        gl.useProgram(prog.p);
        gl.uniformMatrix4fv(prog.un.view, false, view.matrix);
        if (prog.un.eye) gl.uniform3fv(prog.un.eye, this.eye);
        if (prog.un.moon) gl.uniform3fv(prog.un.moon, this.moon);
        if (prog.un.core) gl.uniform3fv(prog.un.core, [1.0, 0.82, 0.58]);
        if (prog.un.time) gl.uniform1f(prog.un.time, t % 10000);
    }

    draw(now) {
        const gl = this.gl, wrapper = this.canvas.parentElement, B = this.buffers;
        const w = wrapper.clientWidth, h = wrapper.clientHeight;
        if (w < 2 || h < 2) return;
        const dpr = Math.min(window.devicePixelRatio || 1, 2, Math.sqrt(MAX_PIXELS / (w * h)));
        const W = Math.round(w * dpr), H = Math.round(h * dpr);
        if (this.canvas.width !== W || this.canvas.height !== H) {
            this.canvas.width = W; this.canvas.height = H;
            this.canvas.style.width = '100%'; this.canvas.style.height = '100%';
        }
        const t = now / 1000;
        gaze.yaw += 0.00045 * Math.min(64, now - (gaze.spunAt || now)) / 16;
        gaze.spunAt = now;
        // Stand back from the core, so it hangs ahead and the ground wraps around it.
        const cp = Math.cos(gaze.pitch);
        const ahead = [cp * Math.sin(gaze.yaw), Math.sin(gaze.pitch), cp * Math.cos(gaze.yaw)];
        this.eye = ahead.map(v => -0.46 * v);
        this.moon = [0.62 * Math.cos(0.07 * t), 0.30 * Math.sin(0.05 * t), 0.62 * Math.sin(0.07 * t)];
        const view = this.view = camera(this.eye, gaze.yaw, gaze.pitch, W / H);
        const ease = smooth(0, 1, (now - this.since) / EASE_MS);

        gl.viewport(0, 0, W, H);
        gl.clearColor(0.02, 0.03, 0.06, 1);
        gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
        gl.enable(gl.DEPTH_TEST);
        gl.depthMask(true);
        gl.disable(gl.BLEND);

        this.use(this.ground, view, t);
        gl.uniform1f(this.ground.un.ease, ease);
        this.bind(this.ground, B.dir, [['dir', 3, 0]]);
        for (const [name, size] of [['h0', 1], ['h1', 1], ['c0', 3], ['c1', 3], ['n0', 3], ['n1', 3]])
            this.bind(this.ground, B[name], [[name, size, 0]]);
        gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, B.faces);
        gl.drawElements(gl.TRIANGLES, this.count, gl.UNSIGNED_SHORT, 0);

        gl.enable(gl.BLEND);
        gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
        this.use(this.sea, view, t);
        this.bind(this.sea, B.dir, [['dir', 3, 0]]);
        gl.drawElements(gl.TRIANGLES, this.count, gl.UNSIGNED_SHORT, 0);

        gl.depthMask(false);
        gl.blendFunc(gl.ONE, gl.ONE);
        this.use(this.lines, view, t);
        this.bind(this.lines, B.segments, [['pos', 3, 0], ['tint', 4, 3]], 7);
        gl.drawArrays(gl.LINES, 0, this.segments);
        this.use(this.sparks, view, t);
        gl.uniform1f(this.sparks.un.scale, H);
        this.bind(this.sparks, B.points, [['pos', 3, 0], ['tint', 4, 3], ['size', 1, 7]], 8);
        gl.drawArrays(gl.POINTS, 0, this.points);
        gl.depthMask(true);
        this.point();
    }

    /** Name the set under the pointer. */
    point() {
        let found = null, best = 0.9975;
        if (this.pointer && this.places) {
            const ray = this.view.ray(...this.pointer);
            for (const place of this.places) {
                const d = unit(place.hub.map((v, i) => v - this.eye[i]));
                const near = d[0] * ray[0] + d[1] * ray[1] + d[2] * ray[2];
                if (near > best) { best = near; found = place; }
            }
        }
        const id = found ? found.set.id : null;
        if (id === this.named) return;
        this.named = id;
        this.note.style.opacity = found ? 1 : 0;
        if (!found) return;
        const s = found.set, pct = (v) => `${Math.round(100 * v)}%`;
        const [letters, digits, space, rest] = s.kinds;
        this.note.innerHTML =
            `<b>Set ${s.id}</b>: ${s.members.length} vectors, ${s.age} admissions old<br>`
            + `price ${s.price.toExponential(1)}, read ${pct(s.use)}<br>`
            + `${pct(letters)} letters, ${pct(digits)} digits, ${pct(space)} space, ${pct(rest)} other`;
    }

    run() {
        const step = (now) => {
            if (!this.canvas.isConnected) {
                this.canvas._world = null;
                this.gl.getExtension('WEBGL_lose_context')?.loseContext();
                return;
            }
            if (now - (this.drawn || 0) > FRAME_MS - 4 && !this.parked(this.canvas)) {
                this.drawn = now;
                this.draw(now);
            }
            requestAnimationFrame(step);
        };
        requestAnimationFrame(step);
    }
}

/**
 * Snapshot renderer. `parked(canvas)` says when to skip a frame (hidden tab, card
 * stacked behind another).
 */
export function renderInnerWorld(canvas, data, parked = () => false) {
    if (!data || !Array.isArray(data.sets) || !data.sets.length) return;
    if (!canvas._world) {
        canvas._world = new World(canvas, parked);
        canvas._world.update(data);
        canvas._world.run();
    } else {
        canvas._world.update(data);
    }
}
