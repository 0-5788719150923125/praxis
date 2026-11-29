// Prism Ball Animation for Logo - Full Featured Version
//
// Shape-shifting based on theme:
// - DARK MODE: Tetrahedron (prism) - the original quantum echo
// - LIGHT MODE: 2x4 Board - "We build during the day"
//
// The 2x4 pattern references the Delta-8 architecture (2 experts × 4 iterations)
// and the construction metaphor from docs/exponentials.md:
//   "You know what carpenters call a 2×4? A board. You know what you build with? Boards."
//
// The spinning, flying 2x4 board is both hilarious and profound - it's a literal
// construction tool oscillating through 3D space, just like the network oscillates
// between expert perspectives to "build" understanding.
//
// On an offline export (the static snapshot) the logo is tethered instead: it
// rests upright on an invisible floor at its anchor and fights to escape only
// during bursts of activity - see updateTether().
import { accentHsl } from './state.js';
import { isOfflineExport } from './theme.js';

// Hue this file's own bolt palette is authored at (matches the green accent) -
// the baseline 'rotate' mode measures its hue delta against. This is a
// property of THIS palette, not theme data, so it stays a local constant
// rather than living in CSS with the rest of the theme interface below.
//
// Module-level, not declared next to where it's used inside the IIFE below:
// Tendril construction happens synchronously during initPrismWhenReady's own
// setup, well before execution would otherwise reach a same-scope `const`
// declared later in the file, and a `const` still in its temporal dead zone
// at that point throws instead of reading its value - exactly what silently
// killed the whole animation the first time a theme constant landed there.
const PRISM_BASE_HUE = 161;

// Wait for canvas to be available (created by renderAppStructure)
(function initPrismWhenReady() {
    const canvas = document.getElementById('prism-canvas');
    if (!canvas) {
        // Canvas not ready yet, try again in a moment
        requestAnimationFrame(initPrismWhenReady);
        return;
    }

    const ctx = canvas.getContext('2d');

    // Pause the loop when the logo scrolls out of view (the header leaves the
    // viewport on mobile). The animate() loop polls `prismOffscreen` and idles
    // while it's true, so the heavy tendril draw never runs off-screen.
    let prismOffscreen = false;
    if ('IntersectionObserver' in window) {
        const io = new IntersectionObserver(
            (entries) => { prismOffscreen = !entries[entries.length - 1].isIntersecting; },
            { threshold: 0 }
        );
        io.observe(canvas);
    }

    // Deterministic mode for scripted captures: ?seed=N swaps in a seeded PRNG,
    // and &paused trades the free-running loop for a window.prismStep() hook.
    // Without the params, behavior is unchanged (rand === Math.random).
    const prismParams = new URLSearchParams(window.location.search);
    const prismSeed = prismParams.get('seed');
    const manualClock = prismSeed !== null && prismParams.has('paused');
    function mulberry32(a) {
        return function () {
            a |= 0;
            a = (a + 0x6d2b79f5) | 0;
            let t = Math.imul(a ^ (a >>> 15), 1 | a);
            t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
            return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
        };
    }
    const rand = prismSeed !== null ? mulberry32(Number(prismSeed) >>> 0) : Math.random;

    // High-DPI canvas setup for zoom resistance
    // Always render at very high resolution to prevent pixelation
    const baseSize = 140; // Canvas render size (25% larger than container)
    // Render at high resolution for crisp zooming. Mobile GPUs choke on the
    // 4x (16x area) supersample, so cap it lower there - a phone's own DPR
    // already keeps a 140px logo sharp at this scale.
    const renderScale = window.innerWidth <= 768 ? 2.5 : 4;
    const renderSize = baseSize * renderScale;

    // Set actual canvas size to high resolution
    canvas.width = renderSize;
    canvas.height = renderSize;

    // Set display size to match the larger canvas (will overflow container slightly)
    canvas.style.width = baseSize + 'px';
    canvas.style.height = baseSize + 'px';

    // Scale context to match high resolution
    ctx.scale(renderScale, renderScale);

    // Use baseSize for all drawing coordinates (the actual canvas size)
    const centerX = baseSize / 2;
    const centerY = baseSize / 2;
    const maxRadius = baseSize * 0.42;

    // 3D rotation angles - GLOBAL for proper pyramid rotation
    let globalRotX = 0;
    let globalRotY = 0;
    let globalRotZ = 0;
    let time = 0;

    // Expose geometry for hybrid mode rendering
    window.prismGeometry = {
        rotX: 0,
        rotY: 0,
        rotZ: 0,
        centerX: centerX,
        centerY: centerY,
        maxRadius: maxRadius,
        // Tetrahedron vertices (will be updated each frame)
        vertices: {
            apex: {x: 0, y: -0.5, z: 0},
            back: {x: 0, y: 0.5, z: -0.577},
            left: {x: -0.5, y: 0.5, z: 0.289},
            right: {x: 0.5, y: 0.5, z: 0.289}
        }
    };

    // Rotation velocities for full 3D rotation
    let rotVelX = 0.003 + rand() * 0.002;
    let rotVelY = 0.005 + rand() * 0.002;
    let rotVelZ = 0.002 + rand() * 0.001;

    // Motion behavior system
    const motionBehaviors = {
        SPINNING: 'spinning',      // Current default behavior
        FLYING: 'flying',          // Smooth forward motion with banking
        SOARING: 'soaring',        // Gentle gliding with lift
        SWOOPING: 'swooping',      // Dramatic diving and climbing
        PEACEFUL: 'peaceful',      // Slow, stable rotation
        HOVERING: 'hovering',      // Nearly still with micro-movements
        TUMBLING: 'tumbling'       // Chaotic tumbling motion
    };

    let currentBehavior = motionBehaviors.SPINNING;
    let behaviorStartTime = 0;
    let behaviorDuration = 5 + rand() * 5; // 5-10 seconds per behavior
    let nextBehavior = null;
    let transitionProgress = 0;
    let transitionDuration = 1.5; // 1.5 second transitions

    // Target velocities for smooth transitions
    let targetVelX = rotVelX;
    let targetVelY = rotVelY;
    let targetVelZ = rotVelZ;

    // Morphing parameters for gentle tetrahedron distortion
    let morphPhase = 0;
    let morphSpeed = 0.01;

    // Wind system for directional surges
    let windState = {
        direction: { x: 0, y: 0, z: 0 },
        strength: 0,
        gustTime: 0,
        gustDuration: 0,
        targetDirection: { x: 0, y: 0, z: 0 },
        currentDirection: { x: 0, y: 0, z: 0 }
    };

    // Turbulence system - dark mode only
    // RANDOM, INFREQUENT jolting - completely independent of hyperactivity
    // Like hitting air pockets - rare, unpredictable, jarring
    let turbulenceState = {
        active: false,
        intensity: 0,
        startTime: 0,
        duration: 0,
        nextCheck: 20 + rand() * 30, // First check at 20-50 seconds (rare!)
        // Rotational jolts (spinning off axis)
        joltRotX: 0,
        joltRotY: 0,
        joltRotZ: 0,
        // Translational jolts (spatial displacement)
        offsetX: 0,
        offsetY: 0,
        decay: 0.95,
        lastJoltTime: 0
    };

    // Propulsion state - separate from turbulence
    // Accumulates during hyperactivity, decays when calm
    let propulsionState = {
        velocityX: 0,  // Current velocity (accumulates during acceleration)
        velocityY: 0,
        positionX: 0,  // Displaced position from anchor
        positionY: 0,
        isActive: false,
        rampPhase: 0  // 0-1 during acceleration ramp
    };

    // Tethered mode (offline exports only). The logo has landed: it sits
    // upright on an invisible floor at its anchor, point to the sky, and only
    // its tendrils move. Each burst of activity (the same surge window that
    // propels the live logo) is an escape attempt: it builds thrust on the
    // ground for a second or two, trembling, then lifts off slowly, straight
    // up, to near the end of its chain. From there it pulls for seconds at a
    // time - holding a heading, drifting around its anchor, or sweeping back
    // and forth - easing gently into any direction: up, down, sideways, toward
    // the viewer or away. The anchor is stronger than the live logo's and
    // snaps it home the moment the burst ends, where it rights itself. Per burst, the live dark-mode logo stays more
    // than 3px out for 6-12s and peaks around 6px, or 10-22px in strong
    // bursts; the chain matches a strong burst's reach, so an attempt never
    // goes further than the flying logo already does.
    const tethered = isOfflineExport();
    const TETHER_DT = 1 / 60;                    // the loop assumes ~60fps (time += 0.012)
    const TETHER_LENGTH = maxRadius * 0.25;      // chain length, ~15px
    const TETHER_SPRING = 90;                    // 1/s^2 - the anchor, always pulling it home
    const TETHER_RETURN_SPRING = 250;            // 1/s^2 - once it gives up: stiffer, and
                                                 // critically damped, so it never swings past
    const TETHER_GRAVITY = 150;                  // px/s^2 - makes the landing a snap
    const TETHER_TURN_RATE = 0.35;               // rad/s - pulling against the anchor, it turns
    const TETHER_TURN_ACCEL = 0.25;              // rad/s^2   slowly, and eases into and out of turns
    const TETHER_VIEW_DISTANCE = 80;             // px - a full-length pull toward the viewer
                                                 // draws it ~1.2x larger, away ~0.85x
    const TETHER_REST_YAW = Math.PI;             // a ridge toward the viewer
    const TETHER_CAMERA_PITCH = 0.075;           // eye level with the floor: just enough upward tilt
                                                 // to cancel the renderer's perspective (2/(2 - 0.3z))
                                                 // on the base plane, so the base reads as a flat line
    const TETHER_SWAY = 0.035;                   // rad - the resting rock, ~2 degrees
    const TETHER_EDGE_GLOW = 0.3;                // every edge stays faintly lit, so a still logo
                                                 // reads as a whole shape, not just its lit edges
    // No rand() here: drawing from the seeded stream at construction would
    // shift every ?seed= capture of the live logo too.
    const tether = {
        fighting: false,
        drive: 0,                        // 0-1 thrust; eases in, cuts out when it gives up
        charge: 0,                       // 0-1 energy built on the ground; drives the tremble
        clock: 0,
        mode: 'charge',
        modeTime: 0,
        modeDuration: 0,
        reach: 0,                        // how far the pull holds it out, fraction of the chain,
        reachTarget: 0,                  // eased toward this pull's reachTarget
        heading: {x: 0, y: 1, z: 0},     // unit pull direction; y up, z toward the viewer
        goal: {x: 0, y: 1, z: 0},        // 'hold': the heading it turns toward
        axis: {x: 0, y: 0, z: 1},        // 'drift' / 'sweep': the heading turns about this
        rate: 0, span: 0,
        turn: {x: 0, y: 0, z: 0},        // angular velocity of the heading (axis * rad/s)
        tugTimer: 0,
        x: 0, y: 0, z: 0,                // offset from the anchor in px; y is height above the floor
        vx: 0, vy: 0, vz: 0,
        tilt: {x: 0, y: 0, z: 0},        // rotation vector (axis * angle) carrying the tip from
                                         // straight up onto the chain, in renderer axes
        twist: 0, twistVel: 0, twistTarget: 0
    };

    const dot3 = (a, b) => a.x * b.x + a.y * b.y + a.z * b.z;
    const cross3 = (a, b) => ({x: a.y * b.z - a.z * b.y, y: a.z * b.x - a.x * b.z, z: a.x * b.y - a.y * b.x});
    function unit3(v) {
        const n = Math.hypot(v.x, v.y, v.z) || 1;
        return {x: v.x / n, y: v.y / n, z: v.z / n};
    }
    // Rodrigues' rotation of v about a unit axis.
    function rotate3(v, axis, angle) {
        const c = Math.cos(angle), s = Math.sin(angle), k = dot3(axis, v) * (1 - c);
        const w = cross3(axis, v);
        return unit3({
            x: v.x * c + w.x * s + axis.x * k,
            y: v.y * c + w.y * s + axis.y * k,
            z: v.z * c + w.z * s + axis.z * k
        });
    }
    function randomUnit3() {
        const z = rand() * 2 - 1, a = rand() * Math.PI * 2, r = Math.sqrt(1 - z * z);
        return {x: r * Math.cos(a), y: r * Math.sin(a), z: z};
    }
    // A random axis perpendicular to v: turning v about it traces a great circle.
    function randomAxisAcross(v) {
        const a = randomUnit3();
        const d = dot3(a, v);
        return unit3({x: a.x - d * v.x, y: a.y - d * v.y, z: a.z - d * v.z});
    }

    // The next sustained pull. Headings are uniform over every direction; the
    // pull eases toward a new one (and a new reach), so the logo drifts around
    // its anchor instead of snapping across.
    function chooseTetherPull() {
        const t = tether;
        const roll = rand();
        t.modeTime = 0;
        t.modeDuration = 5 + rand() * 6;
        t.reachTarget = 0.5 + rand() * 0.5;
        if (roll < 0.4) {
            t.mode = 'hold';
            t.goal = randomUnit3();
        } else if (roll < 0.75) {
            t.mode = 'drift';
            t.axis = randomAxisAcross(t.heading);
            t.rate = 0.1 + rand() * 0.2;
        } else {
            t.mode = 'sweep';
            t.axis = randomAxisAcross(t.heading);
            t.span = 0.4 + rand() * 0.4;
            t.rate = 0.25 + rand() * 0.2;
        }
    }

    // 3x3 rotations in the renderer's axes (x right, y down, z toward the viewer).
    function matMul3(a, b) {
        return a.map((row) => [0, 1, 2].map((j) => row[0] * b[0][j] + row[1] * b[1][j] + row[2] * b[2][j]));
    }
    function rotationX(a) {
        const c = Math.cos(a), s = Math.sin(a);
        return [[1, 0, 0], [0, c, -s], [0, s, c]];
    }
    function rotationY(a) {
        const c = Math.cos(a), s = Math.sin(a);
        return [[c, 0, s], [0, 1, 0], [-s, 0, c]];
    }
    // Rodrigues: the rotation by |v| about v's direction.
    function rotationFromVector(v) {
        const angle = Math.hypot(v.x, v.y, v.z);
        if (angle < 1e-9) return [[1, 0, 0], [0, 1, 0], [0, 0, 1]];
        const x = v.x / angle, y = v.y / angle, z = v.z / angle;
        const c = Math.cos(angle), s = Math.sin(angle), k = 1 - c;
        return [
            [c + x * x * k, x * y * k - z * s, x * z * k + y * s],
            [y * x * k + z * s, c + y * y * k, y * z * k - x * s],
            [z * x * k - y * s, z * y * k + x * s, c + z * z * k]
        ];
    }
    const TETHER_CAMERA = rotationX(TETHER_CAMERA_PITCH);

    // Euler angles in the renderer's order (rotate3D: X, then Y, then Z) for:
    // yaw about the logo's own axis, then the tilt that carries its tip onto
    // the chain, then the camera's downward look.
    function tetherOrientation(yaw, tilt) {
        const m = matMul3(TETHER_CAMERA, matMul3(rotationFromVector(tilt), rotationY(yaw)));
        return {
            rotX: Math.atan2(m[2][1], m[2][2]),
            rotY: Math.asin(Math.max(-1, Math.min(1, -m[2][0]))),
            rotZ: Math.atan2(m[1][0], m[0][0])
        };
    }

    // The tilt that carries the tip (straight up, (0,-1,0) in renderer axes)
    // exactly onto a unit direction (y up): angle acos(up . d) about up x d.
    function tiltOnto(direction) {
        const d = {x: direction.x, y: -direction.y, z: direction.z};
        const angle = Math.acos(Math.max(-1, Math.min(1, -d.y)));
        const across = Math.hypot(d.x, d.z);
        if (across < 1e-6) return angle < 1 ? {x: 0, y: 0, z: 0} : {x: Math.PI, y: 0, z: 0};
        return {x: -d.z / across * angle, y: 0, z: d.x / across * angle};
    }

    function updateTether(bursting) {
        const t = tether;
        const dt = TETHER_DT;

        t.clock += dt;
        if (bursting && !t.fighting) {
            // The burst starts on the ground: it builds thrust, still anchored.
            t.fighting = true;
            t.mode = 'charge';
            t.modeTime = 0;
            t.modeDuration = 1 + rand();
            t.heading = {x: 0, y: 1, z: 0};
            t.turn = {x: 0, y: 0, z: 0};
            t.reach = t.reachTarget = 0;
        } else if (!bursting && t.fighting) {
            t.fighting = false;
            t.charge = 0;
            t.twistTarget = 0;
        }

        if (t.fighting) {
            t.modeTime += dt;
            if (t.mode === 'charge') {
                t.drive = 0;
                t.charge = Math.min(1, t.modeTime / t.modeDuration);
                if (t.modeTime > t.modeDuration) {
                    // Lift-off: thrust swells slowly, straight up, to near the
                    // end of the chain.
                    t.mode = 'lift';
                    t.modeTime = 0;
                    t.modeDuration = 3 + rand() * 1.5;
                    t.reach = t.reachTarget = 0.85 + rand() * 0.15;
                    t.tugTimer = 1 + rand();
                }
            } else if (t.mode === 'lift') {
                const u = Math.min(1, t.modeTime / t.modeDuration);
                t.drive = u * u * (3 - 2 * u);
                if (t.modeTime > t.modeDuration) chooseTetherPull();
            } else {
                t.drive = 1;
                if (t.modeTime > t.modeDuration) chooseTetherPull();
            }
            t.reach += (t.reachTarget - t.reach) * 0.005;

            // Each mode asks for an angular velocity; the heading only gets
            // there within the turn-rate and turn-acceleration limits, so every
            // turn starts, carries on, and ends gently.
            let want = {x: 0, y: 0, z: 0};
            if (t.mode === 'hold') {
                // Toward the goal, slowing in time to stop on it.
                const angle = Math.acos(Math.max(-1, Math.min(1, dot3(t.heading, t.goal))));
                if (angle > 1e-3) {
                    let axis = cross3(t.heading, t.goal);
                    if (Math.hypot(axis.x, axis.y, axis.z) < 1e-6) axis = cross3(t.heading, {x: 1, y: 0, z: 0});
                    axis = unit3(axis);
                    const speed = Math.min(TETHER_TURN_RATE, Math.sqrt(2 * TETHER_TURN_ACCEL * angle) * 0.8);
                    want = {x: axis.x * speed, y: axis.y * speed, z: axis.z * speed};
                }
            } else if (t.mode === 'drift') {
                want = {x: t.axis.x * t.rate, y: t.axis.y * t.rate, z: t.axis.z * t.rate};
            } else if (t.mode === 'sweep') {
                const speed = t.span * t.rate * Math.cos(t.modeTime * t.rate);
                want = {x: t.axis.x * speed, y: t.axis.y * speed, z: t.axis.z * speed};
            }
            const change = {x: want.x - t.turn.x, y: want.y - t.turn.y, z: want.z - t.turn.z};
            const size = Math.hypot(change.x, change.y, change.z);
            const step = Math.min(1, (TETHER_TURN_ACCEL * dt) / (size || 1));
            t.turn = {x: t.turn.x + change.x * step, y: t.turn.y + change.y * step, z: t.turn.z + change.z * step};
            const rate = Math.min(TETHER_TURN_RATE, Math.hypot(t.turn.x, t.turn.y, t.turn.z));
            if (rate > 1e-6) t.heading = rotate3(t.heading, unit3(t.turn), rate * dt);

            // Tugs, once airborne: yanks outward that the chain catches.
            t.tugTimer -= dt;
            if (t.mode !== 'charge' && t.mode !== 'lift' && t.tugTimer <= 0) {
                const yank = (0.4 + rand() * 0.6) * TETHER_LENGTH;
                t.vx += t.heading.x * yank;
                t.vy += t.heading.y * yank;
                t.vz += t.heading.z * yank;
                t.twistTarget = (rand() - 0.5) * 0.3;
                t.tugTimer = 0.8 + rand() * 0.8;
            }
        } else {
            t.drive = Math.max(0, t.drive - dt / 0.12);  // it gives up all at once
        }

        // Thrust holds it `reach` of the way out along its heading (a
        // full-reach pull pins it against the chain); the anchor's spring
        // always pulls it home - loose while it fights, then stiff and
        // critically damped once it gives up, so the snap home lands without
        // rebounding past the anchor. Gravity only acts once the thrust fails,
        // above the floor.
        const thrust = t.drive * t.reach * TETHER_SPRING * TETHER_LENGTH * 1.1;
        const gravity = t.y > 0 ? (1 - t.drive) * TETHER_GRAVITY : 0;
        const spring = t.fighting ? TETHER_SPRING : TETHER_RETURN_SPRING;
        t.vx += (thrust * t.heading.x - spring * t.x) * dt;
        t.vy += (thrust * t.heading.y - spring * t.y - gravity) * dt;
        t.vz += (thrust * t.heading.z - spring * t.z) * dt;
        const damping = Math.exp(-(t.fighting ? 7 : 2 * Math.sqrt(TETHER_RETURN_SPRING)) * dt);
        t.vx *= damping;
        t.vy *= damping;
        t.vz *= damping;
        const wasAbove = t.y >= 0;
        t.x += t.vx * dt;
        t.y += t.vy * dt;
        t.z += t.vz * dt;

        // The chain is a hard limit: at full length it jerks the prism back.
        const r = Math.hypot(t.x, t.y, t.z);
        if (r > TETHER_LENGTH) {
            const n = {x: t.x / r, y: t.y / r, z: t.z / r};
            t.x = n.x * TETHER_LENGTH;
            t.y = n.y * TETHER_LENGTH;
            t.z = n.z * TETHER_LENGTH;
            const outward = t.vx * n.x + t.vy * n.y + t.vz * n.z;
            if (outward > 0) {
                t.vx -= 1.3 * outward * n.x;
                t.vy -= 1.3 * outward * n.y;
                t.vz -= 1.3 * outward * n.z;
            }
        }

        // The floor holds until it is airborne and pulling, when it may go
        // below its anchor; once it gives up, the spring brings it back up
        // first. It lands dead, no bounce, and friction slides it home.
        const airborne = t.fighting && t.mode !== 'charge' && t.mode !== 'lift';
        if (!airborne && wasAbove && t.y < 0) {
            t.y = 0;
            t.vy = 0;
        }
        if (!airborne && t.y === 0) {
            t.vx *= 0.6;
            t.vz *= 0.6;
            t.x *= 0.8;
            t.z *= 0.8;
        }

        // A dog on a chain: the anchor is the center of a sphere, and the tip
        // points exactly along the chain, from the center out to the logo.
        // Over the last fifth of the way home it rights itself, so it lands
        // upright. It trembles with the charge it builds on the ground (less
        // once airborne) and twists slowly on each tug.
        //
        // At rest it is anchored, not rigid: a slow, small rock on two axes,
        // pivoting on its base - side to side, and forward and back, which
        // lifts or dips the base's front corner off the flat line, hinting at
        // the triangle underneath. Once airborne it fades to a trace, so the
        // chain still sets the tip.
        const reach = Math.hypot(t.x, t.y, t.z);
        const onto = reach > 1e-6 ? tiltOnto({x: t.x / reach, y: t.y / reach, z: t.z / reach}) : {x: 0, y: 0, z: 0};
        const engaged = Math.min(1, reach / (0.2 * TETHER_LENGTH));
        const settled = 1 - 0.7 * t.drive;
        const shiver = t.charge * settled * Math.sin(t.clock * 47) * 0.012;
        const rock = {
            x: TETHER_SWAY * settled * (0.6 * Math.sin(t.clock * 0.71 + 1.3) + 0.4 * Math.sin(t.clock * 1.13 + 4.1)),
            y: 0,
            z: TETHER_SWAY * settled * (0.6 * Math.sin(t.clock * 0.53) + 0.4 * Math.sin(t.clock * 0.97 + 2.2))
        };
        t.tilt = {x: onto.x * engaged + rock.x, y: onto.y * engaged, z: onto.z * engaged + shiver + rock.z};
        // Shift the logo so the rock pivots on the base's center (0, 0.5, 0)
        // rather than the shape's own center.
        const rocked = rotationFromVector(rock);
        const slip = [-rocked[0][1] * 0.5, (1 - rocked[1][1]) * 0.5, -rocked[2][1] * 0.5];
        const pivot = TETHER_CAMERA.map((row) => row[0] * slip[0] + row[1] * slip[1] + row[2] * slip[2]);
        t.twistVel += ((t.twistTarget - t.twist) * 6.25 - 3.5 * t.twistVel) * dt;
        t.twist += t.twistVel * dt;

        // The offset goes through the same camera as the shape, so the tip
        // and the way it moves agree on screen.
        const cp = TETHER_CAMERA;
        const screenY = cp[1][1] * -t.y + cp[1][2] * t.z;
        const depth = cp[2][1] * -t.y + cp[2][2] * t.z;
        return {
            ...tetherOrientation(TETHER_REST_YAW + t.twist, t.tilt),
            offsetX: t.x + pivot[0] * maxRadius,
            offsetY: screenY + pivot[1] * maxRadius * 0.8,
            depthScale: TETHER_VIEW_DISTANCE / (TETHER_VIEW_DISTANCE - depth)
        };
    }

    // Rubber band anchor system - pulls prism back to center
    // The further from center, the stronger the pull (Hooke's law)
    const anchorStrength = 0.12; // Spring constant (stronger for dark mode)

    // Update propulsion physics - like a car accelerating
    // Brief ramp up, then cruising at displaced position, fighting anchor
    function updatePropulsion(tendrils, lightMode, dt = 0.016) {
        /**
         * Propulsion system with acceleration physics.
         *
         * DARK MODE ONLY:
         * - Hyperactive mode (>30 tendrils) acts like engines firing
         * - Brief acceleration ramp (like car accelerating)
         * - Cruising: settled at displaced position, straining against anchor
         * - Anchor pulls back harder as distance increases (diminishing returns)
         * - When hyperactivity ends, prism decelerates and returns to center
         *
         * LIGHT MODE: Disabled
         */

        // Light mode: no propulsion
        if (lightMode) {
            // Decay any existing propulsion state
            propulsionState.velocityX *= 0.9;
            propulsionState.velocityY *= 0.9;
            propulsionState.positionX *= 0.9;
            propulsionState.positionY *= 0.9;
            propulsionState.isActive = false;
            return { x: 0, y: 0 };
        }

        const tendrilCount = tendrils.length;
        const isHyperactive = tendrilCount > 30;

        if (isHyperactive) {
            // HYPERACTIVE: Engines firing!
            if (!propulsionState.isActive) {
                // Just entered hyperactive mode - start acceleration ramp
                propulsionState.isActive = true;
                propulsionState.rampPhase = 0;
            }

            // Acceleration ramp (brief, like car accelerating)
            if (propulsionState.rampPhase < 1) {
                propulsionState.rampPhase = Math.min(1, propulsionState.rampPhase + 0.02); // Ramp over ~50 frames (~0.8 seconds)
            }

            // Calculate thrust direction from tendril aggregate
            let thrustDirX = 0;
            let thrustDirY = 0;
            let sampleCount = 0;

            const sampleStep = Math.max(1, Math.floor(tendrilCount / 20));
            for (let i = 0; i < tendrilCount; i += sampleStep) {
                const tendril = tendrils[i];
                if (tendril.opacity > 0.2) {
                    thrustDirX += tendril.baseDirection.x * tendril.opacity;
                    thrustDirY += tendril.baseDirection.y * tendril.opacity;
                    sampleCount++;
                }
            }

            if (sampleCount > 0) {
                thrustDirX /= sampleCount;
                thrustDirY /= sampleCount;

                const mag = Math.sqrt(thrustDirX * thrustDirX + thrustDirY * thrustDirY);
                if (mag > 0) {
                    thrustDirX /= mag;
                    thrustDirY /= mag;
                }
            }

            // Polynomial power growth (x^2.5 for smooth but strong acceleration)
            const hyperactivityFactor = Math.min(1, (tendrilCount - 30) / 70);
            const thrustPower = Math.pow(hyperactivityFactor, 2.5); // Polynomial growth

            // Smooth acceleration ramp (no jarring - pure stable stretching)
            // Power increases during ramp, then sustains
            const rampCurve = Math.sin(propulsionState.rampPhase * Math.PI / 2); // Smooth ease-in curve
            const maxAccel = 2.0; // Strong but stable
            const accel = thrustPower * maxAccel * rampCurve;

            // Update velocity SMOOTHLY (no jarring)
            propulsionState.velocityX += thrustDirX * accel;
            propulsionState.velocityY += thrustDirY * accel;

            // Strong damping for stability (prevents jarring oscillations)
            const damping = 0.94;
            propulsionState.velocityX *= damping;
            propulsionState.velocityY *= damping;

        } else {
            // NOT HYPERACTIVE: Deceleration phase
            if (propulsionState.isActive) {
                propulsionState.isActive = false;
                propulsionState.rampPhase = 0;
            }

            // Decelerate smoothly (like car coasting to stop)
            propulsionState.velocityX *= 0.93;
            propulsionState.velocityY *= 0.93;
        }

        // Update position based on velocity
        propulsionState.positionX += propulsionState.velocityX;
        propulsionState.positionY += propulsionState.velocityY;

        // Apply rubber band anchor force to position
        // This creates the tension - position wants to grow, anchor pulls back
        const anchorPull = 0.08; // Restoring force strength
        propulsionState.positionX -= propulsionState.positionX * anchorPull;
        propulsionState.positionY -= propulsionState.positionY * anchorPull;

        return {
            x: propulsionState.positionX,
            y: propulsionState.positionY
        };
    }

    function applyRubberBandAnchor(offsetX, offsetY, lightMode) {
        /**
         * Rubber band physics: pulls prism back to center.
         * The further from center, the stronger the restoring force (Hooke's law).
         *
         * F = -k * displacement
         *
         * DARK MODE: Stronger anchor to counteract exponential propulsion
         * - Creates visible tension against exponential tendril thrust
         * - Diminishing returns: can pull away but anchor fights back harder
         * - The ship strains against its chain but cannot escape
         *
         * LIGHT MODE: No anchor needed (no propulsion to fight)
         *
         * This creates the "chained to a point in space and time" feeling.
         */

        // Stronger anchor in dark mode to counteract exponential propulsion
        const k = lightMode ? anchorStrength : anchorStrength * 1.8;

        // Calculate restoring force (towards center)
        // Force increases linearly with distance (Hooke's law)
        const restoreX = -offsetX * k;
        const restoreY = -offsetY * k;

        return { x: restoreX, y: restoreY };
    }

    function updateWind(time) {
        // Random gusts every few seconds
        if (time - windState.gustTime > windState.gustDuration) {
            // New gust
            windState.gustTime = time;
            windState.gustDuration = 2 + rand() * 3; // 2-5 seconds

            // Random direction (favoring horizontal for dandelion effect)
            const angle = rand() * Math.PI * 2;
            windState.targetDirection = {
                x: Math.cos(angle),
                y: (rand() - 0.5) * 0.2, // less vertical movement
                z: Math.sin(angle)
            };
            windState.strength = 0.3 + rand() * 0.7;
        }

        // Smooth transition between wind directions
        const transitionSpeed = 0.05;
        windState.currentDirection.x += (windState.targetDirection.x - windState.currentDirection.x) * transitionSpeed;
        windState.currentDirection.y += (windState.targetDirection.y - windState.currentDirection.y) * transitionSpeed;
        windState.currentDirection.z += (windState.targetDirection.z - windState.currentDirection.z) * transitionSpeed;

        // Fade in/out wind strength
        const gustProgress = (time - windState.gustTime) / windState.gustDuration;
        const envelope = Math.sin(gustProgress * Math.PI); // smooth in/out

        return {
            x: windState.currentDirection.x * windState.strength * envelope,
            y: windState.currentDirection.y * windState.strength * envelope,
            z: windState.currentDirection.z * windState.strength * envelope,
            strength: windState.strength * envelope
        };
    }

    function updateTurbulence(time) {
        /**
         * Turbulence system - DARK MODE ONLY
         *
         * Simulates aircraft turbulence: periodic, random, infrequent jolts that
         * jostle the prism off its rotational axis. Creates waves of turbulence
         * that complement (don't replace) the existing rotation behaviors.
         *
         * Think: flying through rough air - sudden jolts, recovery, more jolts
         */

        // Only activate in dark mode
        if (isLightMode()) {
            turbulenceState.active = false;
            turbulenceState.joltRotX *= 0.8; // Quick decay if switching modes
            turbulenceState.joltRotY *= 0.8;
            turbulenceState.joltRotZ *= 0.8;
            turbulenceState.offsetX *= 0.8;
            turbulenceState.offsetY *= 0.8;
            return { rotX: 0, rotY: 0, rotZ: 0, offsetX: 0, offsetY: 0 };
        }

        // Check if it's time to consider turbulence (completely independent of surges/hyperactivity)
        if (!turbulenceState.active && time >= turbulenceState.nextCheck) {
            // Lower chance - turbulence is RARE (20% when checked)
            if (rand() < 0.2) {
                // TURBULENCE TRIGGERED!
                turbulenceState.active = true;
                turbulenceState.startTime = time;
                turbulenceState.duration = 3 + rand() * 5; // 3-8 seconds of sustained jolts
                turbulenceState.intensity = 0.6 + rand() * 0.4; // 0.6-1.0 intensity
                turbulenceState.lastJoltTime = time;
            }

            // Schedule next check (20-50 seconds from now - INFREQUENT)
            turbulenceState.nextCheck = time + 20 + rand() * 30;
        }

        // Apply turbulence jolts if active
        if (turbulenceState.active) {
            const elapsed = time - turbulenceState.startTime;

            // End turbulence after duration
            if (elapsed > turbulenceState.duration) {
                turbulenceState.active = false;
                turbulenceState.intensity = 0;
            } else {
                // Sustained turbulence: continuous random jolts of varying magnitude
                // Like flying through asteroid field - constant bumping
                const timeSinceLastJolt = time - turbulenceState.lastJoltTime;

                // Variable jolt frequency: sometimes rapid fire, sometimes sparse
                const joltInterval = 0.05 + rand() * 0.15; // 50-200ms between jolts

                if (timeSinceLastJolt > joltInterval) {
                    turbulenceState.lastJoltTime = time;

                    // Mix of small bumps (70%) and larger jolts (30%)
                    const isLargeJolt = rand() < 0.3;
                    const magnitude = isLargeJolt ?
                        turbulenceState.intensity * (1.5 + rand()) :  // Large jolt: 1.5-2.5x
                        turbulenceState.intensity * (0.3 + rand() * 0.4); // Small bump: 0.3-0.7x

                    // Rotational jolts (spinning off axis)
                    const joltRotMagnitude = magnitude * (0.015 + rand() * 0.02);
                    turbulenceState.joltRotX += (rand() - 0.5) * joltRotMagnitude;
                    turbulenceState.joltRotY += (rand() - 0.5) * joltRotMagnitude;
                    turbulenceState.joltRotZ += (rand() - 0.5) * joltRotMagnitude;

                    // Spatial displacement jolts (fuzzy anchor - actually moves position)
                    const joltPosMagnitude = magnitude * (10 + rand() * 15);
                    turbulenceState.offsetX += (rand() - 0.5) * joltPosMagnitude;
                    turbulenceState.offsetY += (rand() - 0.5) * joltPosMagnitude;
                }

                // Envelope: fade in/out turbulence intensity over duration
                const progress = elapsed / turbulenceState.duration;
                const envelope = Math.sin(progress * Math.PI); // Smooth in, smooth out

                // Apply decay to all jolts (they naturally settle)
                turbulenceState.joltRotX *= turbulenceState.decay;
                turbulenceState.joltRotY *= turbulenceState.decay;
                turbulenceState.joltRotZ *= turbulenceState.decay;
                turbulenceState.offsetX *= turbulenceState.decay;
                turbulenceState.offsetY *= turbulenceState.decay;

                return {
                    rotX: turbulenceState.joltRotX * envelope,
                    rotY: turbulenceState.joltRotY * envelope,
                    rotZ: turbulenceState.joltRotZ * envelope,
                    offsetX: turbulenceState.offsetX * envelope,
                    offsetY: turbulenceState.offsetY * envelope,
                    intensity: turbulenceState.intensity * envelope
                };
            }
        }

        // Decay jolts even when not active (smooth return to calm)
        turbulenceState.joltRotX *= 0.85;
        turbulenceState.joltRotY *= 0.85;
        turbulenceState.joltRotZ *= 0.85;
        turbulenceState.offsetX *= 0.85;
        turbulenceState.offsetY *= 0.85;

        return { rotX: 0, rotY: 0, rotZ: 0, offsetX: 0, offsetY: 0, intensity: 0 };
    }

    // Tendril class for each electric beam
    class Tendril {
        constructor(index) {
            this.index = index;
            this.reset();
        }

        reset() {
            // Origin at the true center of the shape (0, 0, 0)
            this.origin = {x: 0, y: 0, z: 0};

            // Check if we're in light mode for 2x4 board targets
            const lightMode = isLightMode();

            // 25% chance to target edges/vertices for better shape definition
            if (rand() < 0.25) {
                let targets;

                if (lightMode) {
                    // Target 2x4 board vertices and edge midpoints
                    // Using same dimensions as get2x4Edges
                    const w = 0.45, h = 1.575, d = 0.225;
                    targets = [
                        // 8 corners of the board
                        {x: -w/2, y: -h/2, z: d/2},   // front top left
                        {x: w/2, y: -h/2, z: d/2},    // front top right
                        {x: -w/2, y: h/2, z: d/2},    // front bottom left
                        {x: w/2, y: h/2, z: d/2},     // front bottom right
                        {x: -w/2, y: -h/2, z: -d/2},  // back top left
                        {x: w/2, y: -h/2, z: -d/2},   // back top right
                        {x: -w/2, y: h/2, z: -d/2},   // back bottom left
                        {x: w/2, y: h/2, z: -d/2},    // back bottom right
                        // Edge midpoints for better coverage
                        {x: 0, y: -h/2, z: d/2},      // front top edge center
                        {x: 0, y: h/2, z: d/2},       // front bottom edge center
                        {x: -w/2, y: 0, z: d/2},      // front left edge center
                        {x: w/2, y: 0, z: d/2}        // front right edge center
                    ];
                } else {
                    // Target tetrahedron vertices and edges (dark mode)
                    targets = [
                        // Base triangle corners (centered tetrahedron)
                        {x: 0, y: 0.5, z: -0.577},      // back vertex
                        {x: -0.5, y: 0.5, z: 0.289},     // left vertex
                        {x: 0.5, y: 0.5, z: 0.289},      // right vertex
                        // Apex
                        {x: 0, y: -0.5, z: 0},
                        // Edge midpoints for better edge coverage
                        {x: -0.25, y: 0.5, z: -0.144},   // back-left edge
                        {x: 0.25, y: 0.5, z: -0.144},    // back-right edge
                        {x: 0, y: 0.5, z: 0.289},        // left-right edge
                        {x: 0, y: 0, z: -0.289},         // apex edges
                        {x: -0.25, y: 0, z: 0.144},
                        {x: 0.25, y: 0, z: 0.144}
                    ];
                }

                const target = targets[Math.floor(rand() * targets.length)];

                // Add some noise to avoid perfect lines
                this.baseDirection = {
                    x: target.x + (rand() - 0.5) * 0.3,
                    y: target.y + (rand() - 0.5) * 0.3,
                    z: target.z + (rand() - 0.5) * 0.3
                };
            } else {
                // Generate random 3D direction for organic look
                const phi = rand() * Math.PI * 2; // Azimuth
                const theta = (rand() - 0.5) * Math.PI; // Full sphere coverage

                this.baseDirection = {
                    x: Math.cos(theta) * Math.cos(phi),
                    y: Math.sin(theta),
                    z: Math.cos(theta) * Math.sin(phi)
                };
            }

            // Normalize direction
            const mag = Math.sqrt(
                this.baseDirection.x ** 2 +
                this.baseDirection.y ** 2 +
                this.baseDirection.z ** 2
            );
            this.baseDirection.x /= mag;
            this.baseDirection.y /= mag;
            this.baseDirection.z /= mag;

            this.lifetime = 0;
            this.maxLifetime = 30 + rand() * 40;
            this.opacity = 0;
            this.growing = true;
            this.thickness = 0.5 + rand() * 1.5;
            this.waveSpeed = 0.02 + rand() * 0.02;
            this.waveAmount = 0.02 + rand() * 0.02;
            this.color = this.generateColor();
            this.phaseOffset = rand() * Math.PI * 2;
            this.lengthProgress = 0;
            this.state = 'growing';
            this.escapeWorldAnchor = null;
            this.willEscape = rand() < 0.3; // 30% chance of escaping
        }

        generateColor() {
            const colors = [
                { r: 34, g: 139, b: 34 },   // Forest green
                { r: 0, g: 255, b: 127 },    // Spring green
                { r: 50, g: 205, b: 50 },    // Lime green
                { r: 124, g: 252, b: 0 },    // Lawn green
                { r: 173, g: 255, b: 47 },   // Green yellow
                { r: 144, g: 238, b: 144 },  // Light green
                { r: 152, g: 251, b: 152 },  // Pale green
            ];
            return tintForAccent(colors[Math.floor(rand() * colors.length)]);
        }

        // Detect proximity to 2x4 board edges for enhanced glow (light mode)
        detect2x4EdgeProximity(point3D) {
            // 2x4 box dimensions - using same dimensions
            const w = 0.45, h = 1.575, d = 0.225;
            const bounds = {
                min: {x: -w/2, y: -h/2, z: -d/2},
                max: {x: w/2, y: h/2, z: d/2}
            };

            // Distance to each face of the box
            const distX = Math.min(
                Math.abs(point3D.x - bounds.min.x),
                Math.abs(point3D.x - bounds.max.x)
            );
            const distY = Math.min(
                Math.abs(point3D.y - bounds.min.y),
                Math.abs(point3D.y - bounds.max.y)
            );
            const distZ = Math.min(
                Math.abs(point3D.z - bounds.min.z),
                Math.abs(point3D.z - bounds.max.z)
            );

            // Minimum distance to any face
            const minDist = Math.min(distX, distY, distZ);

            return {
                distance: minDist,
                isNearEdge: minDist < 0.08,
                glowIntensity: Math.max(0, 1 - minDist / 0.08)
            };
        }

        // Detect proximity to pyramid edges for enhanced glow (dark mode)
        detectEdgeProximity(point3D) {
            // Calculate distance to pyramid boundaries
            const yNorm = point3D.y;
            const maxExtent = (yNorm + 1) / 2; // pyramid width at this height

            // Distance to nearest edge in x and z directions
            const xEdgeDist = maxExtent - Math.abs(point3D.x);
            const zEdgeDist = maxExtent - Math.abs(point3D.z);
            const minEdgeDist = Math.min(xEdgeDist, zEdgeDist);

            // Also check distance to apex edges
            const distToApex = Math.sqrt(point3D.x * point3D.x + point3D.z * point3D.z);
            const apexEdgeDist = Math.abs(distToApex - Math.abs(yNorm + 1) * 0.5);

            const finalDist = Math.min(minEdgeDist, apexEdgeDist);

            return {
                distance: finalDist,
                isNearEdge: finalDist < 0.15, // threshold for "near edge"
                glowIntensity: Math.max(0, 1 - finalDist / 0.15)
            };
        }

        // Rotate a 3D point
        rotate3D(point, rotX, rotY, rotZ) {
            let { x, y, z } = point;

            // Rotate around X axis
            const cosX = Math.cos(rotX);
            const sinX = Math.sin(rotX);
            const y1 = y * cosX - z * sinX;
            const z1 = y * sinX + z * cosX;
            y = y1;
            z = z1;

            // Rotate around Y axis
            const cosY = Math.cos(rotY);
            const sinY = Math.sin(rotY);
            const x1 = x * cosY + z * sinY;
            const z2 = -x * sinY + z * cosY;
            x = x1;
            z = z2;

            // Rotate around Z axis
            const cosZ = Math.cos(rotZ);
            const sinZ = Math.sin(rotZ);
            const x2 = x * cosZ - y * sinZ;
            const y2 = x * sinZ + y * cosZ;

            return { x: x2, y: y2, z: z2 };
        }

        unrotate3D(point, rotX, rotY, rotZ) {
            let { x, y, z } = point;

            // Reverse Z-axis rotation
            let cos = Math.cos(-rotZ);
            let sin = Math.sin(-rotZ);
            let tempX = x * cos - y * sin;
            let tempY = x * sin + y * cos;
            x = tempX;
            y = tempY;

            // Reverse Y-axis rotation
            cos = Math.cos(-rotY);
            sin = Math.sin(-rotY);
            tempX = x * cos + z * sin;
            let tempZ = -x * sin + z * cos;
            x = tempX;
            z = tempZ;

            // Reverse X-axis rotation
            cos = Math.cos(-rotX);
            sin = Math.sin(-rotX);
            tempY = y * cos - z * sin;
            tempZ = y * sin + z * cos;
            y = tempY;
            z = tempZ;

            return { x, y, z };
        }

        // Ray-box intersection for 2x4 board (light mode)
        find2x4Intersection(direction) {
            // Simple AABB (axis-aligned bounding box) ray intersection
            // 2x4 dimensions - long but not TOO unwieldy
            const w = 0.45, h = 1.575, d = 0.225;
            const bounds = {
                min: {x: -w/2, y: -h/2, z: -d/2},
                max: {x: w/2, y: h/2, z: d/2}
            };

            let maxT = 0.8; // Max tendril length

            // March along ray and check if we're inside the box
            for (let t = 0.02; t <= 1.0; t += 0.03) {
                const point = {
                    x: this.origin.x + direction.x * t,
                    y: this.origin.y + direction.y * t,
                    z: this.origin.z + direction.z * t
                };

                // Check if outside box bounds
                if (point.x < bounds.min.x || point.x > bounds.max.x ||
                    point.y < bounds.min.y || point.y > bounds.max.y ||
                    point.z < bounds.min.z || point.z > bounds.max.z) {
                    maxT = Math.min(maxT, t * 0.9);
                    break;
                }
            }

            return Math.min(maxT, 0.8);
        }

        // Ray-tetrahedron intersection in LOCAL space (dark mode)
        findPyramidIntersection(direction) {
            // Cache the result for this direction
            if (this.cachedIntersection &&
                this.cachedDirection === direction) {
                return this.cachedIntersection;
            }

            let maxT = 0.8; // Reduced max distance to keep tendrils more contained

            // More accurate intersection test with tighter bounds
            for (let t = 0.02; t <= 1.5; t += 0.03) { // Slightly finer steps
                const point = {
                    x: this.origin.x + direction.x * t,
                    y: this.origin.y + direction.y * t,
                    z: this.origin.z + direction.z * t
                };

                // Stricter tetrahedron bounds check
                if (point.y < -0.48 || point.y > 0.48) { // Slightly tighter bounds
                    maxT = Math.min(maxT, t * 0.9); // Scale down to keep inside
                    break;
                }

                // More accurate triangular base check
                const height = (point.y + 0.5); // 0 at apex, 1 at base
                if (height > 0.01) { // Small epsilon to avoid division issues
                    const scale = height * 0.95; // Slightly smaller scale for better containment
                    const scaledX = point.x / scale;
                    const scaledZ = point.z / scale;

                    // Tighter triangular boundary for better containment
                    if (scaledZ < -0.55 || scaledZ > 0.27 ||
                        Math.abs(scaledX) > 0.48) {
                        maxT = Math.min(maxT, t * 0.85); // Further reduce to stay inside
                        break;
                    }
                }
            }

            // Cache the result
            this.cachedDirection = direction;
            this.cachedIntersection = Math.min(maxT, 0.8);
            return this.cachedIntersection;
        }

        update() {
            this.lifetime++;

            // Grow the tendril quickly
            if (this.lengthProgress < 1) {
                this.lengthProgress = Math.min(1, this.lengthProgress + 0.1);
            }

            // Faster fade in/out for mass spawns
            if (this.growing) {
                this.opacity = Math.min(0.6, this.opacity + 0.05);
                if (this.lifetime > this.maxLifetime * 0.6) {
                    this.growing = false;
                }
            } else {
                this.opacity = Math.max(0, this.opacity - 0.03);
                if (this.opacity <= 0) {
                    this.reset();
                }
            }
        }

        draw(shadowPass = false, drawCenterX = centerX, drawCenterY = centerY) {
            // Find intersection with shape in LOCAL space
            // Use 2x4 box in light mode, tetrahedron in dark mode
            const lightMode = isLightMode();
            const maxLength = lightMode ?
                this.find2x4Intersection(this.baseDirection) :
                this.findPyramidIntersection(this.baseDirection);

            // AT ESCAPE: Capture anchor point
            if (this.state === 'growing' && this.lengthProgress >= 1 && this.willEscape) {
                this.state = 'escaped';
                const localTip = {
                    x: this.origin.x + this.baseDirection.x * maxLength,
                    y: this.origin.y + this.baseDirection.y * maxLength,
                    z: this.origin.z + this.baseDirection.z * maxLength
                };
                // The crucial step: transform to world space and store it
                this.escapeWorldAnchor = this.rotate3D(localTip, globalRotX, globalRotY, globalRotZ);
            }

            // Generate the tendril path
            const segments = [];
            const segmentCount = 15; // Good segment count for detail
            let maxEdgeGlow = 0; // Track maximum edge proximity for this tendril

            let pathDirection = this.baseDirection;
            let pathLength = maxLength * this.lengthProgress;

            if (this.state === 'escaped' && this.escapeWorldAnchor) {
                const localAnchor = this.unrotate3D(this.escapeWorldAnchor, globalRotX, globalRotY, globalRotZ);
                const dirToAnchor = {
                    x: localAnchor.x - this.origin.x,
                    y: localAnchor.y - this.origin.y,
                    z: localAnchor.z - this.origin.z
                };
                const mag = Math.sqrt(dirToAnchor.x ** 2 + dirToAnchor.y ** 2 + dirToAnchor.z ** 2);
                if (mag > 0) {
                    pathDirection = { x: dirToAnchor.x / mag, y: dirToAnchor.y / mag, z: dirToAnchor.z / mag };
                }
                pathLength = mag;
            }

            for (let i = 0; i <= segmentCount; i++) {
                const t = i / segmentCount;
                const adjustedT = t;

                // Add subtle wave motion
                const wave1 = Math.sin(this.lifetime * this.waveSpeed + t * 5 + this.phaseOffset) * this.waveAmount;
                const wave2 = Math.cos(this.lifetime * this.waveSpeed * 0.7 + t * 4) * this.waveAmount * 0.7;

                // Calculate position in LOCAL space (from origin at center)
                const localPos = {
                    x: this.origin.x + pathDirection.x * adjustedT * pathLength + wave1 * (1 - t * 0.5),
                    y: this.origin.y + pathDirection.y * adjustedT * pathLength + wave2 * (1 - t * 0.5),
                    z: this.origin.z + pathDirection.z * adjustedT * pathLength + wave1 * 0.3 * (1 - t * 0.5)
                };

                let edgeGlow = 0;
                if (this.state !== 'escaped') {
                    // Check edge proximity for enhanced effects
                    // Use correct detection based on light mode
                    const lightMode = isLightMode();
                    const edgeInfo = lightMode ?
                        this.detect2x4EdgeProximity(localPos) :
                        this.detectEdgeProximity(localPos);
                    maxEdgeGlow = Math.max(maxEdgeGlow, edgeInfo.glowIntensity);
                    edgeGlow = edgeInfo.glowIntensity;
                }

                // Apply GLOBAL pyramid rotation
                const worldPos = this.rotate3D(localPos, globalRotX, globalRotY, globalRotZ);

                // Project to 2D with perspective
                const perspective = 2 / (2 - worldPos.z * 0.3);
                const x2D = drawCenterX + worldPos.x * maxRadius * perspective;
                const y2D = drawCenterY + worldPos.y * maxRadius * perspective * 0.8;

                segments.push({
                    x: x2D,
                    y: y2D,
                    z: worldPos.z,
                    t: t,
                    edgeGlow: edgeGlow
                });
            }

            // Draw the tendril
            if (segments.length < 2) return;

            ctx.beginPath();
            ctx.moveTo(segments[0].x, segments[0].y);

            // Draw smooth curve
            for (let i = 1; i < segments.length - 1; i++) {
                const xc = (segments[i].x + segments[i + 1].x) / 2;
                const yc = (segments[i].y + segments[i + 1].y) / 2;
                ctx.quadraticCurveTo(segments[i].x, segments[i].y, xc, yc);
            }

            const last = segments[segments.length - 1];
            ctx.lineTo(last.x, last.y);

            if (shadowPass) {
                // Shadow rendering for light mode - very subtle dark glow
                ctx.strokeStyle = `rgba(0, 0, 0, ${this.opacity * 0.25})`; // Much more transparent
                ctx.lineWidth = (this.thickness * (1 - last.t * 0.3)) + 1.5; // Much thinner outline
                ctx.lineCap = 'round';
                ctx.lineJoin = 'round';

                // Softer, subtler blur
                ctx.shadowBlur = 4;
                ctx.shadowColor = `rgba(0, 0, 0, ${this.opacity * 0.15})`; // Very light shadow
                ctx.stroke();
                ctx.shadowBlur = 0;
            } else {
                // Normal rendering
                const gradient = ctx.createLinearGradient(
                    segments[0].x, segments[0].y,
                    last.x, last.y
                );

                gradient.addColorStop(0, `rgba(255, 255, 255, ${this.opacity * 0.9})`);
                gradient.addColorStop(0.3, `rgba(${this.color.r}, ${this.color.g}, ${this.color.b}, ${this.opacity})`);
                gradient.addColorStop(0.8, `rgba(${this.color.r}, ${this.color.g}, ${this.color.b}, ${this.opacity * 0.7})`);
                gradient.addColorStop(1, `rgba(255, 255, 255, ${this.opacity * 0.5})`);

                ctx.strokeStyle = gradient;
                ctx.lineWidth = this.thickness * (1 - last.t * 0.3);
                ctx.lineCap = 'round';
                ctx.lineJoin = 'round';

                // Shadow effects for edge proximity
                const isSurge = tendrils.length > 30;
                if (isSurge && maxEdgeGlow > 0.5) {
                    // Only apply shadow during significant edge proximity
                    ctx.shadowBlur = 10;
                    ctx.shadowColor = `rgba(${this.color.r}, ${this.color.g}, ${this.color.b}, ${this.opacity * 0.4})`;
                    ctx.stroke();
                    ctx.shadowBlur = 0;
                } else {
                    ctx.stroke();
                }

                // Endpoint spot
                if (this.lengthProgress > 0.9 && this.thickness > 1 && this.opacity > 0.3) {
                    ctx.beginPath();
                    ctx.arc(last.x, last.y, 1.5, 0, Math.PI * 2);
                    ctx.fillStyle = `rgba(255, 255, 255, ${this.opacity * 0.4})`;
                    ctx.fill();
                }
            }
        }
    }

    // Tendril management
    const minTendrils = 3;
    const normalTendrils = 12;
    const surgeTendrils = 50;
    // Cap the tendril count - each is a gradient-stroked, shadow-blurred path
    // (drawn twice in light mode), so the ceiling bounds the per-frame cost.
    // Lower on mobile where that fill rate is the bottleneck.
    const maxTendrils = window.innerWidth <= 768 ? 120 : 200;
    const tendrils = [];

    // Initialize with a few tendrils
    for (let i = 0; i < minTendrils; i++) {
        tendrils.push(new Tendril(i));
    }

    let tendrilIndex = minTendrils;
    let lastSurgeTime = -1000;
    let frameCount = 0;

    // 2x4 Board edge definitions (for light mode)
    // "We build during the day" - a literal construction board
    function get2x4Edges(morphFactor = 0) {
        // Gentle morphing for the board (less dramatic than tetrahedron)
        const morph1 = Math.sin(morphPhase) * morphFactor;
        const morph2 = Math.cos(morphPhase * 1.3) * morphFactor;
        const morph3 = Math.sin(morphPhase * 0.7) * morphFactor;

        // 2x4 board dimensions - just right for unwieldiness
        // Real 2x4: 1.5" x 3.5" (finished dimensions)
        // Made longer and more board-like for visual impact
        const w = 0.45;   // Width (the "2" in 2x4)
        const h = 1.575;  // Height (the "4" in 2x4) - nice long board
        const d = 0.225;  // Depth (thickness)

        // Define 8 vertices of the rectangular board (centered at origin)
        const vertices = {
            // Front face (z = +d/2)
            ftl: {x: -w/2 + morph1 * 0.03, y: -h/2 + morph2 * 0.03, z: d/2},   // front top left
            ftr: {x: w/2 + morph2 * 0.03, y: -h/2 + morph3 * 0.03, z: d/2},    // front top right
            fbl: {x: -w/2 + morph3 * 0.03, y: h/2 + morph1 * 0.03, z: d/2},    // front bottom left
            fbr: {x: w/2 + morph1 * 0.03, y: h/2 + morph2 * 0.03, z: d/2},     // front bottom right

            // Back face (z = -d/2)
            btl: {x: -w/2 + morph2 * 0.03, y: -h/2 + morph1 * 0.03, z: -d/2},  // back top left
            btr: {x: w/2 + morph3 * 0.03, y: -h/2 + morph2 * 0.03, z: -d/2},   // back top right
            bbl: {x: -w/2 + morph1 * 0.03, y: h/2 + morph3 * 0.03, z: -d/2},   // back bottom left
            bbr: {x: w/2 + morph2 * 0.03, y: h/2 + morph1 * 0.03, z: -d/2}     // back bottom right
        };

        // Define 12 edges of the box (the board)
        return [
            // Front face edges (4)
            {start: vertices.ftl, end: vertices.ftr, type: 'top'},
            {start: vertices.ftr, end: vertices.fbr, type: 'side'},
            {start: vertices.fbr, end: vertices.fbl, type: 'bottom'},
            {start: vertices.fbl, end: vertices.ftl, type: 'side'},

            // Back face edges (4)
            {start: vertices.btl, end: vertices.btr, type: 'top'},
            {start: vertices.btr, end: vertices.bbr, type: 'side'},
            {start: vertices.bbr, end: vertices.bbl, type: 'bottom'},
            {start: vertices.bbl, end: vertices.btl, type: 'side'},

            // Connecting edges (4) - front to back
            {start: vertices.ftl, end: vertices.btl, type: 'depth'},
            {start: vertices.ftr, end: vertices.btr, type: 'depth'},
            {start: vertices.fbl, end: vertices.bbl, type: 'depth'},
            {start: vertices.fbr, end: vertices.bbr, type: 'depth'}
        ];
    }

    // Easter egg: bolt a horizontal cross-bar onto the vertical 2x4 board to form a "t"
    // / Christian cross. Only ever drawn in LIGHT mode while BOTH the LOGS easter egg
    // (data-accent="blue") and the Gymnasium "Evaluate" tool (data-eval) are engaged.
    function shouldDrawCross() {
        const root = document.documentElement;
        return isLightMode()
            && root.getAttribute('data-accent') === 'blue'
            && root.hasAttribute('data-eval');
    }

    // The cross-bar is the same board laid across, bolted onto the upper third of the
    // vertical 2x4 - same beam thickness (w x d), so the original board's proportions are
    // unchanged; this only ADDS the second axis. Local space, so it rotates with the board.
    function getCrossBarEdges(morphFactor = 0) {
        const morph1 = Math.sin(morphPhase) * morphFactor;
        const morph2 = Math.cos(morphPhase * 1.3) * morphFactor;
        const morph3 = Math.sin(morphPhase * 0.7) * morphFactor;

        const w = 0.45, d = 0.225;   // match the 2x4 beam's width + depth
        const cw = 0.95;             // arm span (x) of the cross-bar
        const ch = w;                // thickness (y) - same as the beam
        const crossY = -0.2625;      // upper third (board spans y in [-h/2, h/2], top = -h/2)
        const x0 = -cw / 2, x1 = cw / 2;
        const y0 = crossY - ch / 2, y1 = crossY + ch / 2;

        const vertices = {
            ftl: {x: x0 + morph1 * 0.03, y: y0 + morph2 * 0.03, z: d / 2},
            ftr: {x: x1 + morph2 * 0.03, y: y0 + morph3 * 0.03, z: d / 2},
            fbl: {x: x0 + morph3 * 0.03, y: y1 + morph1 * 0.03, z: d / 2},
            fbr: {x: x1 + morph1 * 0.03, y: y1 + morph2 * 0.03, z: d / 2},
            btl: {x: x0 + morph2 * 0.03, y: y0 + morph1 * 0.03, z: -d / 2},
            btr: {x: x1 + morph3 * 0.03, y: y0 + morph2 * 0.03, z: -d / 2},
            bbl: {x: x0 + morph1 * 0.03, y: y1 + morph3 * 0.03, z: -d / 2},
            bbr: {x: x1 + morph2 * 0.03, y: y1 + morph1 * 0.03, z: -d / 2}
        };

        return [
            {start: vertices.ftl, end: vertices.ftr, type: 'top'},
            {start: vertices.ftr, end: vertices.fbr, type: 'side'},
            {start: vertices.fbr, end: vertices.fbl, type: 'bottom'},
            {start: vertices.fbl, end: vertices.ftl, type: 'side'},
            {start: vertices.btl, end: vertices.btr, type: 'top'},
            {start: vertices.btr, end: vertices.bbr, type: 'side'},
            {start: vertices.bbr, end: vertices.bbl, type: 'bottom'},
            {start: vertices.bbl, end: vertices.btl, type: 'side'},
            {start: vertices.ftl, end: vertices.btl, type: 'depth'},
            {start: vertices.ftr, end: vertices.btr, type: 'depth'},
            {start: vertices.fbl, end: vertices.bbl, type: 'depth'},
            {start: vertices.fbr, end: vertices.bbr, type: 'depth'}
        ];
    }

    // Tetrahedron edge definitions with morphing (for dark mode)
    function getPyramidEdges(morphFactor = 0) {
        // Morphing distortion factors
        const morph1 = Math.sin(morphPhase) * morphFactor;
        const morph2 = Math.cos(morphPhase * 1.3) * morphFactor;
        const morph3 = Math.sin(morphPhase * 0.7) * morphFactor;

        // Define tetrahedron vertices (centered at 0,0,0 for proper rotation)
        const vertices = {
            // Base triangle vertices (at y = 0.5)
            b1: {x: 0 + morph1 * 0.1, y: 0.5, z: -0.577 + morph2 * 0.05},      // back vertex
            b2: {x: -0.5 + morph2 * 0.08, y: 0.5, z: 0.289 + morph3 * 0.05},   // left vertex
            b3: {x: 0.5 + morph3 * 0.08, y: 0.5, z: 0.289 + morph1 * 0.05},    // right vertex
            // Apex (at y = -0.5 for centering)
            apex: {x: 0 + morph2 * 0.05, y: -0.5 + morph1 * 0.1, z: 0 + morph3 * 0.05}
        };

        // Define edges (only 6 edges for tetrahedron)
        return [
            // Base edges (3)
            {start: vertices.b1, end: vertices.b2, type: 'base'},
            {start: vertices.b2, end: vertices.b3, type: 'base'},
            {start: vertices.b3, end: vertices.b1, type: 'base'},
            // Apex edges (3)
            {start: vertices.b1, end: vertices.apex, type: 'apex'},
            {start: vertices.b2, end: vertices.apex, type: 'apex'},
            {start: vertices.b3, end: vertices.apex, type: 'apex'}
        ];
    }

    // Optimized edge illumination calculation
    let edgeIlluminationCache = new Map();
    let lastCacheFrame = -1;

    function calculateEdgeIllumination(edge, tendrils, frameCount) {
        // Cache illumination values per frame
        if (frameCount !== lastCacheFrame) {
            edgeIlluminationCache.clear();
            lastCacheFrame = frameCount;
        }

        const cacheKey = `${edge.start.x},${edge.start.y},${edge.start.z}-${edge.end.x},${edge.end.y},${edge.end.z}`;
        if (edgeIlluminationCache.has(cacheKey)) {
            return edgeIlluminationCache.get(cacheKey);
        }

        let illumination = 0;
        const proximityThreshold = 0.4;
        let totalContribution = 0;

        // Sample tendrils for edge illumination
        const skipFactor = tendrils.length > 100 ? 3 : tendrils.length > 50 ? 2 : 1;
        const maxSamples = 30;
        let sampledCount = 0;

        for (let idx = 0; idx < tendrils.length && sampledCount < maxSamples; idx += skipFactor) {
            sampledCount++;
            const tendril = tendrils[idx];

            // Skip invisible tendrils
            if (tendril.opacity < 0.1) continue;

            // Check tendril proximity to edge
            const maxLength = tendril.cachedIntersection || 0.8;
            const endT = tendril.lengthProgress;

            // Check multiple points along tendril for edge proximity
            for (let sample = 0; sample <= 2; sample++) {
                const t = sample * 0.4 * endT;

                // Calculate position from tendril origin
                const origin = tendril.origin || {x: 0, y: 0, z: 0};
                const pos = {
                    x: origin.x + tendril.baseDirection.x * t * maxLength,
                    y: origin.y + tendril.baseDirection.y * t * maxLength,
                    z: origin.z + tendril.baseDirection.z * t * maxLength
                };

                // Quick distance check
                const dist = pointToLineDistanceSquared(pos, edge.start, edge.end);

                if (dist < proximityThreshold * proximityThreshold) {
                    const actualDist = Math.sqrt(dist);
                    const proximity = 1 - (actualDist / proximityThreshold);
                    totalContribution += proximity * tendril.opacity * 0.5;
                }
            }
        }

        illumination = Math.min(1, totalContribution);
        edgeIlluminationCache.set(cacheKey, illumination);
        return illumination;
    }

    // Optimized squared distance calculation (avoids sqrt)
    function pointToLineDistanceSquared(point, lineStart, lineEnd) {
        const line = {
            x: lineEnd.x - lineStart.x,
            y: lineEnd.y - lineStart.y,
            z: lineEnd.z - lineStart.z
        };

        const toPoint = {
            x: point.x - lineStart.x,
            y: point.y - lineStart.y,
            z: point.z - lineStart.z
        };

        const lineLengthSq = line.x * line.x + line.y * line.y + line.z * line.z;
        if (lineLengthSq === 0) return toPoint.x * toPoint.x + toPoint.y * toPoint.y + toPoint.z * toPoint.z;

        const t = Math.max(0, Math.min(1, (toPoint.x * line.x + toPoint.y * line.y + toPoint.z * line.z) / lineLengthSq));

        const closest = {
            x: lineStart.x + t * line.x - point.x,
            y: lineStart.y + t * line.y - point.y,
            z: lineStart.z + t * line.z - point.z
        };

        return closest.x * closest.x + closest.y * closest.y + closest.z * closest.z;
    }

    // Draw pyramid edges with illumination
    function drawPyramidEdges(edges, tendrils, frameCount, shadowPass = false, drawCenterX = centerX, drawCenterY = centerY) {
        ctx.save();

        for (let edge of edges) {
            // Calculate illumination for this edge
            let illumination = calculateEdgeIllumination(edge, tendrils, frameCount);
            if (tethered) illumination = Math.max(illumination, TETHER_EDGE_GLOW);

            // Only draw if there's some illumination
            if (illumination > 0.01) {
                // Rotate edge vertices
                const rotatedStart = tendrils[0].rotate3D(edge.start, globalRotX, globalRotY, globalRotZ);
                const rotatedEnd = tendrils[0].rotate3D(edge.end, globalRotX, globalRotY, globalRotZ);

                // Project to 2D
                const perspectiveStart = 2 / (2 - rotatedStart.z * 0.3);
                const perspectiveEnd = 2 / (2 - rotatedEnd.z * 0.3);

                const x1 = drawCenterX + rotatedStart.x * maxRadius * perspectiveStart;
                const y1 = drawCenterY + rotatedStart.y * maxRadius * perspectiveStart * 0.8;
                const x2 = drawCenterX + rotatedEnd.x * maxRadius * perspectiveEnd;
                const y2 = drawCenterY + rotatedEnd.y * maxRadius * perspectiveEnd * 0.8;

                // Draw edge with illumination-based opacity
                ctx.beginPath();
                ctx.moveTo(x1, y1);
                ctx.lineTo(x2, y2);

                if (shadowPass) {
                    // Shadow rendering for light mode - very subtle
                    ctx.strokeStyle = `rgba(0, 0, 0, ${illumination * 0.5})`; // Much lighter
                    ctx.lineWidth = 3 + illumination * 2; // Thinner lines
                    ctx.shadowBlur = 10;
                    ctx.shadowColor = `rgba(0, 0, 0, ${illumination * 0.3})`; // Very subtle shadow
                    ctx.stroke();
                } else {
                    // Normal rendering
                    const gradient = ctx.createLinearGradient(x1, y1, x2, y2);
                    const baseOpacity = illumination * 0.6;
                    const glowOpacity = illumination * 0.3;

                    // Edge type affects color
                    if (edge.type === 'apex') {
                        gradient.addColorStop(0, tintRgba(50, 205, 50, baseOpacity));
                        gradient.addColorStop(0.5, tintRgba(144, 238, 144, baseOpacity * 1.2));
                        gradient.addColorStop(1, tintRgba(152, 251, 152, baseOpacity));
                    } else {
                        gradient.addColorStop(0, tintRgba(34, 139, 34, baseOpacity));
                        gradient.addColorStop(0.5, tintRgba(50, 205, 50, baseOpacity * 1.2));
                        gradient.addColorStop(1, tintRgba(34, 139, 34, baseOpacity));
                    }

                    ctx.strokeStyle = gradient;
                    ctx.lineWidth = 1 + illumination * 1.5;

                    // Add glow effect
                    ctx.shadowBlur = 5 + illumination * 15;
                    ctx.shadowColor = tintRgba(144, 238, 144, glowOpacity);

                    ctx.stroke();
                }
            }
        }

        ctx.restore();
    }

    // Check if we're in light mode
    function isLightMode() {
        return document.documentElement.getAttribute('data-theme') !== 'dark';
    }

    // Accent re-tint: the green palette is the default; how another accent (the
    // logs panel's blue, the offline snapshot's orange, ...) re-tints it is
    // declared entirely in CSS (variables.css's --accent-tint-mode/-rotate),
    // not here - a new accent needs only its own [data-accent] CSS block, never
    // a change to this file. Two strategies:
    //   'rotate' (default) shifts every bolt's hue by a fixed or hue-delta-
    //     derived amount - keeps this palette's spread, so it reads as a
    //     "family" of the target color.
    //   'pin' collapses every color onto the accent's own hue/sat (accentHsl,
    //     shared with the rest of the app's accent system), keeping only the
    //     source's lightness - guarantees hitting one exact color, for accents
    //     whose target would otherwise land outside this palette's hue spread
    //     (rotating this file's wide green spread far enough to reach orange
    //     overshot some of it past red into magenta).
    function accentTintMode() {
        return getComputedStyle(document.documentElement).getPropertyValue('--accent-tint-mode').trim() || 'rotate';
    }
    function accentHueRotation() {
        const override = getComputedStyle(document.documentElement).getPropertyValue('--accent-tint-rotate').trim();
        if (override) return parseFloat(override) || 0;
        const [hue] = accentHsl();
        return hue - PRISM_BASE_HUE;
    }
    function tintForAccent(c) {
        if (accentTintMode() === 'pin') {
            const [hue, sat] = accentHsl();
            const [, , l] = rgbToHsl(c.r, c.g, c.b);
            const [r, g, b] = hslToRgb(hue, sat, l);
            return { r, g, b };
        }
        const rot = accentHueRotation();
        if (!rot) return c;
        const [h, s, l] = rgbToHsl(c.r, c.g, c.b);
        const [r, g, b] = hslToRgb(h + rot, s, l);
        return { r, g, b };
    }
    // Tint a green rgb and return an rgba() string (for the structural-line gradients).
    function tintRgba(r, g, b, a) {
        const c = tintForAccent({ r, g, b });
        return `rgba(${c.r}, ${c.g}, ${c.b}, ${a})`;
    }
    function rgbToHsl(r, g, b) {
        r /= 255; g /= 255; b /= 255;
        const max = Math.max(r, g, b), min = Math.min(r, g, b);
        const l = (max + min) / 2, d = max - min;
        let h = 0, s = 0;
        if (d !== 0) {
            s = l > 0.5 ? d / (2 - max - min) : d / (max + min);
            if (max === r) h = (g - b) / d + (g < b ? 6 : 0);
            else if (max === g) h = (b - r) / d + 2;
            else h = (r - g) / d + 4;
            h *= 60;
        }
        return [h, s, l];
    }
    function hslToRgb(h, s, l) {
        h = (((h % 360) + 360) % 360) / 360;
        if (s === 0) { const v = Math.round(l * 255); return [v, v, v]; }
        const hue2rgb = (p, q, t) => {
            if (t < 0) t += 1;
            if (t > 1) t -= 1;
            if (t < 1 / 6) return p + (q - p) * 6 * t;
            if (t < 1 / 2) return q;
            if (t < 2 / 3) return p + (q - p) * (2 / 3 - t) * 6;
            return p;
        };
        const q = l < 0.5 ? l * (1 + s) : l + s - l * s;
        const p = 2 * l - q;
        return [
            Math.round(hue2rgb(p, q, h + 1 / 3) * 255),
            Math.round(hue2rgb(p, q, h) * 255),
            Math.round(hue2rgb(p, q, h - 1 / 3) * 255),
        ];
    }

    // Select next random behavior with weighted probabilities
    function selectNextBehavior() {
        const weights = {
            [motionBehaviors.SPINNING]: 15,
            [motionBehaviors.FLYING]: 20,
            [motionBehaviors.SOARING]: 20,
            [motionBehaviors.SWOOPING]: 10,
            [motionBehaviors.PEACEFUL]: 20,
            [motionBehaviors.HOVERING]: 10,
            [motionBehaviors.TUMBLING]: 5
        };

        // Don't repeat the same behavior immediately
        weights[currentBehavior] = 0;

        const totalWeight = Object.values(weights).reduce((a, b) => a + b, 0);
        let random = rand() * totalWeight;

        for (const [behavior, weight] of Object.entries(weights)) {
            random -= weight;
            if (random <= 0) {
                return behavior;
            }
        }
        return motionBehaviors.PEACEFUL; // Fallback
    }

    // Calculate target velocities based on behavior
    function calculateBehaviorVelocities(behavior, elapsed) {
        const t = elapsed / 1000; // Convert to seconds

        switch (behavior) {
            case motionBehaviors.SPINNING:
                // Original spinning behavior
                return {
                    x: 0.003 + rand() * 0.002,
                    y: 0.005 + rand() * 0.002,
                    z: 0.002 + rand() * 0.001
                };

            case motionBehaviors.FLYING:
                // Smooth forward motion with banking turns
                const flyAngle = t * 0.3;
                return {
                    x: 0.002 + Math.sin(flyAngle) * 0.003,
                    y: 0.008, // Steady forward rotation
                    z: Math.cos(flyAngle * 0.7) * 0.002
                };

            case motionBehaviors.SOARING:
                // Gentle gliding with occasional lift
                const soarPhase = t * 0.2;
                return {
                    x: Math.sin(soarPhase) * 0.002,
                    y: 0.003 + Math.sin(soarPhase * 0.5) * 0.002,
                    z: Math.cos(soarPhase * 0.3) * 0.001
                };

            case motionBehaviors.SWOOPING:
                // Dramatic diving and climbing
                const swoopPhase = t * 0.5;
                return {
                    x: Math.sin(swoopPhase) * 0.01,
                    y: 0.005 + Math.cos(swoopPhase) * 0.008,
                    z: Math.sin(swoopPhase * 1.5) * 0.003
                };

            case motionBehaviors.PEACEFUL:
                // Very slow, stable rotation
                return {
                    x: 0.0005,
                    y: 0.001,
                    z: 0.0003
                };

            case motionBehaviors.HOVERING:
                // Nearly still with micro-movements
                const hoverPhase = t * 2;
                return {
                    x: Math.sin(hoverPhase) * 0.0003,
                    y: 0.0002 + Math.cos(hoverPhase * 0.7) * 0.0002,
                    z: Math.sin(hoverPhase * 1.3) * 0.0001
                };

            case motionBehaviors.TUMBLING:
                // Chaotic tumbling
                return {
                    x: (rand() - 0.5) * 0.02,
                    y: (rand() - 0.5) * 0.02,
                    z: (rand() - 0.5) * 0.015
                };

            default:
                return { x: rotVelX, y: rotVelY, z: rotVelZ };
        }
    }

    // Smooth interpolation function
    function smoothInterpolate(current, target, factor) {
        return current + (target - current) * factor;
    }

    // The live logo's free flight: behavior-driven spin, turbulence jolts, and
    // propulsion during surges. Advances the global rotation in place and
    // returns the offset from the anchor.
    function updateFlight(lightMode) {
        // Behavior system update
        const behaviorElapsed = time - behaviorStartTime;

        // Check if it's time to transition to a new behavior
        if (behaviorElapsed > behaviorDuration && !nextBehavior) {
            nextBehavior = selectNextBehavior();
            transitionProgress = 0;
        }

        // Handle behavior transitions
        if (nextBehavior) {
            transitionProgress += 0.012 / transitionDuration;

            if (transitionProgress >= 1) {
                // Complete the transition
                currentBehavior = nextBehavior;
                nextBehavior = null;
                behaviorStartTime = time;
                behaviorDuration = 4 + rand() * 8; // 4-12 seconds
                transitionProgress = 0;
            }
        }

        // Calculate target velocities based on current behavior
        const behaviorVels = calculateBehaviorVelocities(
            nextBehavior || currentBehavior,
            behaviorElapsed * 1000
        );

        // Smoothly interpolate to target velocities
        const smoothFactor = nextBehavior ? transitionProgress * 0.1 : 0.05;
        targetVelX = behaviorVels.x;
        targetVelY = behaviorVels.y;
        targetVelZ = behaviorVels.z;

        rotVelX = smoothInterpolate(rotVelX, targetVelX, smoothFactor);
        rotVelY = smoothInterpolate(rotVelY, targetVelY, smoothFactor);
        rotVelZ = smoothInterpolate(rotVelZ, targetVelZ, smoothFactor);

        // Update turbulence (dark mode only)
        const turbulence = updateTurbulence(time);

        // Apply rotation velocities WITH turbulence jolts
        // Turbulence adds to rotation angles directly (not velocities)
        // This creates the "jostled off axis" feeling - sudden angular displacement
        globalRotX += rotVelX + turbulence.rotX;
        globalRotY += rotVelY + turbulence.rotY;
        globalRotZ += rotVelZ + turbulence.rotZ;

        // Update propulsion physics (dark mode only)
        // Car-like acceleration: brief ramp, cruise at offset, decelerate when calm
        const propulsion = updatePropulsion(tendrils, lightMode);

        // Combine all spatial offsets:
        // - Turbulence jolts (random bumps - dark mode only)
        // - Propulsion displacement (sustained pull-away during hyperactivity - dark mode only)
        return {
            x: turbulence.offsetX + propulsion.x,
            y: turbulence.offsetY + propulsion.y
        };
    }

    // Animation loop
    function animate() {
        if (!manualClock) requestAnimationFrame(animate);

        // Yield the main thread + compositor when there's nothing to gain by
        // drawing: during a tab slide (competes with the transition), when the
        // page is backgrounded, or when the logo has scrolled out of view. The
        // rAF is already re-queued above, so these are cheap idle frames.
        if (window.__animPaused || document.hidden || prismOffscreen) return;

        // Clear canvas
        ctx.clearRect(0, 0, baseSize, baseSize);

        // Update time
        time += 0.012;

        // Check mode once for all physics calculations
        const lightMode = isLightMode();

        // Slow wave that times the bursts of activity (surges below); a
        // tethered logo fights its anchor for as long as one lasts.
        const surgeProbability = Math.sin(time * 0.15);

        let totalOffsetX, totalOffsetY;
        let depthScale = 1;
        if (tethered) {
            const pose = updateTether(surgeProbability > 0.7);
            globalRotX = pose.rotX;
            globalRotY = pose.rotY;
            globalRotZ = pose.rotZ;
            totalOffsetX = pose.offsetX;
            totalOffsetY = pose.offsetY;
            depthScale = pose.depthScale;
        } else {
            ({ x: totalOffsetX, y: totalOffsetY } = updateFlight(lightMode));
        }

        // Update exposed geometry for hybrid mode (with morphing)
        const morph1 = Math.sin(morphPhase) * 0.15; // Same morphFactor as used in rendering
        const morph2 = Math.cos(morphPhase * 1.3) * 0.15;
        const morph3 = Math.sin(morphPhase * 0.7) * 0.15;

        window.prismGeometry.rotX = globalRotX;
        window.prismGeometry.rotY = globalRotY;
        window.prismGeometry.rotZ = globalRotZ;
        window.prismGeometry.vertices = {
            apex: {x: 0 + morph2 * 0.05, y: -0.5 + morph1 * 0.1, z: 0 + morph3 * 0.05},
            back: {x: 0 + morph1 * 0.1, y: 0.5, z: -0.577 + morph2 * 0.05},
            left: {x: -0.5 + morph2 * 0.08, y: 0.5, z: 0.289 + morph3 * 0.05},
            right: {x: 0.5 + morph3 * 0.08, y: 0.5, z: 0.289 + morph1 * 0.05}
        };

        // Fuzzy anchoring: Apply combined offsets to center point
        // The prism can drift away (propulsion + turbulence) but is pulled back (anchor)
        // Like a ship on a chain - it can move, but there's always tension pulling it back
        const turbulentCenterX = centerX + totalOffsetX;
        const turbulentCenterY = centerY + totalOffsetY;

        // Expose turbulent center for hybrid mode
        window.prismGeometry.turbulentCenterX = turbulentCenterX;
        window.prismGeometry.turbulentCenterY = turbulentCenterY;
        window.prismGeometry.depthScale = depthScale;

        // Update morphing phase
        morphPhase += morphSpeed;

        // Calculate spawn intensity with MASSIVE surges
        const baseWave = Math.sin(time * 0.3) * 0.5 + 0.5;
        const mediumWave = Math.sin(time * 0.7 + Math.PI/4) * 0.3 + 0.3;
        const fastWave = Math.sin(time * 1.5 - Math.PI/3) * 0.2 + 0.2;

        // HUGE surge events - rare but massive
        let surgeMultiplier = 1;

        if (surgeProbability > 0.95 && time - lastSurgeTime > 5) {
            // MASSIVE surge event!
            surgeMultiplier = 10 + rand() * 15; // Scaled down for logo
            lastSurgeTime = time;
        } else if (surgeProbability > 0.7) {
            // Medium surge
            surgeMultiplier = 3 + rand() * 5;
        }

        const baseIntensity = (baseWave + mediumWave + fastWave) / 3;
        const spawnIntensity = Math.min(1, baseIntensity * surgeMultiplier);

        // Calculate target tendril count
        let targetCount;
        if (surgeMultiplier > 10) {
            // Large surge
            targetCount = Math.floor(40 + rand() * 60);
        } else if (surgeMultiplier > 3) {
            // Medium surge
            targetCount = Math.floor(20 + rand() * 20);
        } else {
            // Normal oscillation
            targetCount = Math.floor(minTendrils + (normalTendrils - minTendrils) * baseIntensity);
        }

        // Spawn tendrils during surges
        if (tendrils.length < targetCount) {
            const spawnRate = surgeMultiplier > 10 ? 5 : 2;
            for (let i = 0; i < spawnRate && tendrils.length < Math.min(targetCount, maxTendrils); i++) {
                tendrils.push(new Tendril(tendrilIndex++));
            }
        }

        // Sort tendrils by z-depth occasionally for performance
        if (frameCount % 3 === 0) {
            tendrils.sort((a, b) => {
                // Use cached z-values if available
                if (!a.sortZ || frameCount !== a.lastSortFrame) {
                    const aRotated = a.rotate3D(a.baseDirection, globalRotX, globalRotY, globalRotZ);
                    a.sortZ = aRotated.z;
                    a.lastSortFrame = frameCount;
                }
                if (!b.sortZ || frameCount !== b.lastSortFrame) {
                    const bRotated = b.rotate3D(b.baseDirection, globalRotX, globalRotY, globalRotZ);
                    b.sortZ = bRotated.z;
                    b.lastSortFrame = frameCount;
                }
                return a.sortZ - b.sortZ;
            });
        }

        // Update all tendrils first
        for (let i = 0; i < tendrils.length; i++) {
            tendrils[i].update();
        }

        // Get morphed shape edges (2x4 board in light mode, tetrahedron in dark mode)
        // Reuse lightMode variable already declared above
        const shapeEdges = lightMode ?
            (shouldDrawCross()
                ? get2x4Edges(0.15).concat(getCrossBarEdges(0.15))   // easter egg: "t" / cross
                : get2x4Edges(0.15)) :   // 2x4 board - "We build during the day"
            getPyramidEdges(0.15);       // Tetrahedron - for dark mode

        // SHADOW PASS: Draw shadows first if in light mode
        if (lightMode) {
            ctx.save();
            ctx.globalAlpha = 0.5; // Even more subtle overall transparency

            // Draw shadow tendrils (light mode uses stable center)
            for (let i = 0; i < tendrils.length; i++) {
                tendrils[i].draw(true, centerX, centerY); // shadowPass = true
            }

            // Draw shadow shape edges
            drawPyramidEdges(shapeEdges, tendrils, frameCount, true, centerX, centerY); // shadowPass = true

            ctx.restore();
        }

        // NORMAL PASS: Draw actual elements on top

        // Draw central core that responds to surges
        const coreSize = 5 + Math.sin(time * 2) * 1 + Math.min(10, surgeMultiplier);
        const coreGlow = 0.5 + Math.min(0.5, surgeMultiplier * 0.02);

        // Core shadow in light mode
        if (isLightMode()) {
            ctx.save();
            ctx.shadowBlur = 15;
            ctx.shadowColor = 'rgba(0, 0, 0, 0.4)';
            ctx.beginPath();
            ctx.arc(centerX, centerY, coreSize + 2, 0, Math.PI * 2);
            ctx.fillStyle = 'rgba(0, 0, 0, 0.3)';
            ctx.fill();
            ctx.restore();
        }

        // Core uses turbulent center in dark mode, stable center in light mode.
        // A tethered logo lifts in both; light mode's shadow stays on the floor.
        const coreCenterX = lightMode && !tethered ? centerX : turbulentCenterX;
        const coreCenterY = lightMode && !tethered ? centerY : turbulentCenterY;

        // Depth: nearer the viewer draws larger (tethered pulls only; the
        // live logo stays at depthScale 1). The floor shadow above stays put.
        ctx.save();
        if (depthScale !== 1) {
            ctx.translate(coreCenterX, coreCenterY);
            ctx.scale(depthScale, depthScale);
            ctx.translate(-coreCenterX, -coreCenterY);
        }

        const coreGradient = ctx.createRadialGradient(coreCenterX, coreCenterY, 0, coreCenterX, coreCenterY, coreSize * 1.5);
        coreGradient.addColorStop(0, `rgba(255, 255, 255, ${coreGlow})`);
        coreGradient.addColorStop(0.3, tintRgba(200, 255, 200, coreGlow * 0.8));
        coreGradient.addColorStop(0.6, tintRgba(50, 205, 50, coreGlow * 0.5));
        coreGradient.addColorStop(1, tintRgba(34, 139, 34, 0.05));

        ctx.beginPath();
        ctx.arc(coreCenterX, coreCenterY, coreSize, 0, Math.PI * 2);
        ctx.fillStyle = coreGradient;
        ctx.fill();

        // Core glow during surges
        if (surgeMultiplier > 5) {
            ctx.shadowBlur = 20;
            ctx.shadowColor = tintRgba(144, 238, 144, 0.5);
            ctx.fill();
            ctx.shadowBlur = 0;
        }

        // Draw shape edges with proximity-based illumination
        // (2x4 board in light mode, tetrahedron in dark mode)
        // Use turbulent center in dark mode for jostling effect
        drawPyramidEdges(shapeEdges, tendrils, frameCount, false, coreCenterX, coreCenterY); // shadowPass = false
        frameCount++;

        // Draw all tendrils with turbulent center
        for (let i = 0; i < tendrils.length; i++) {
            tendrils[i].draw(false, coreCenterX, coreCenterY); // shadowPass = false
        }
        ctx.restore();

        // Clean up dead tendrils - aggressive cleanup after surges
        if (surgeMultiplier <= 1 && tendrils.length > targetCount + 10) {
            // Fast cleanup after surge
            const removeCount = Math.min(10, tendrils.length - targetCount);
            for (let i = 0; i < removeCount; i++) {
                tendrils.shift();
            }
        } else if (tendrils.length > maxTendrils) {
            // Hard limit
            tendrils.splice(0, tendrils.length - maxTendrils);
        }
    }

    if (manualClock) {
        window.prismStep = animate;
    } else {
        animate();
    }
})();