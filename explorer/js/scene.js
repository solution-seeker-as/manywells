/*
  Copyright (C) 2024 Solution Seeker AS
  Licensed under the PolyForm Noncommercial License 1.0.0 (see LICENSE).
  Commercial use requires a license from Solution Seeker AS.

  The 3D well: rock, trajectory, casing, tubing coloured by a variable, surface equipment, labels and flow particles.
  Scene units are metres; x is the horizontal displacement, y = -TVD. The pipes are drawn about 200 times wider than
  they are.
*/
(function () {
  'use strict';
  const MWT = window.MWT;

  const R_TUB = 13; // Drawn tubing radius (m); the real one is 6.2 cm
  const R_CAS = 24; // Drawn casing radius
  const FACE_Z = -34; // The rock's cut face, just behind the casing
  const STEP = 2; // m between the path's samples
  const VALVE_Y = 95; // Height of the wellhead's wing outlet, choke and flowline

  const LAYERS = [
    [0, 180, 'soil', '#5b4636', 'Clay and gravel'],
    [180, 620, 'sand', '#8a7350', 'Sandstone'],
    [620, 1050, 'shale', '#4b5563', 'Shale'],
    [1050, 1450, 'lime', '#5f7382', 'Limestone'],
    [1450, 1880, 'shale', '#3f4652', 'Shale'],
    [1880, 2060, 'cap', '#30353f', 'Cap rock (seal)'],
    [2060, 2260, 'res', '#a0783a', 'Reservoir sandstone'],
    [2260, 2600, 'shale', '#2b313b', 'Shale'],
  ];

  function patternTexture(THREE, kind, base) {
    const c = document.createElement('canvas');
    c.width = c.height = 128;
    const g = c.getContext('2d');
    g.fillStyle = base;
    g.fillRect(0, 0, 128, 128);
    let seed = kind.length * 977;
    const rnd = () => ((seed = (seed * 16807) % 2147483647) / 2147483647);
    const shade = (a) => `rgba(0,0,0,${a})`;
    const light = (a) => `rgba(255,255,255,${a})`;
    if (kind === 'sand' || kind === 'soil' || kind === 'res') {
      for (let k = 0; k < (kind === 'soil' ? 260 : 380); k++) {
        g.fillStyle = rnd() < 0.5 ? shade(0.25) : light(0.12);
        g.beginPath();
        g.arc(rnd() * 128, rnd() * 128, 0.6 + rnd() * 1.4, 0, 7);
        g.fill();
      }
      if (kind === 'res') {
        for (let k = 0; k < 70; k++) {
          g.fillStyle = 'rgba(40,22,5,0.75)';
          g.beginPath();
          g.arc(rnd() * 128, rnd() * 128, 1.2 + rnd() * 2.2, 0, 7);
          g.fill();
        }
      }
    } else if (kind === 'shale' || kind === 'cap') {
      for (let y = 3; y < 128; y += 6 + Math.floor(rnd() * 4)) {
        g.strokeStyle = shade(0.28);
        g.lineWidth = 1;
        g.beginPath();
        g.moveTo(0, y);
        for (let x = 0; x <= 128; x += 16) g.lineTo(x, y + (rnd() - 0.5) * 1.5);
        g.stroke();
      }
    } else if (kind === 'lime') {
      g.strokeStyle = shade(0.25);
      for (let r = 0; r < 8; r++) {
        const y = r * 16;
        g.beginPath();
        g.moveTo(0, y);
        g.lineTo(128, y);
        g.stroke();
        for (let x = (r % 2) * 16; x < 128; x += 32) {
          g.beginPath();
          g.moveTo(x, y);
          g.lineTo(x, y + 16);
          g.stroke();
        }
      }
    }
    const t = new THREE.CanvasTexture(c);
    t.colorSpace = THREE.SRGBColorSpace;
    t.wrapS = t.wrapT = THREE.RepeatWrapping;
    return t;
  }

  class WellScene {
    constructor(container, labelsEl, libs) {
      const THREE = (this.THREE = libs.THREE);
      this.CSS2DObject = libs.CSS2DObject;
      this.container = container;
      this.frame = { left: 0, right: 0, bottom: 0, top: 0 };
      this.lapse = 40;
      this.flowOn = true;
      this.root = null;
      this.parts = {};
      this.labels = {};
      this.labelsOn = true;
      this.onHover = null;
      this.onPick = null;
      this.onPart = null;

      const renderer = (this.renderer = new THREE.WebGLRenderer({ antialias: true }));
      renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
      renderer.setClearColor(0x0a0f1d);
      container.appendChild(renderer.domElement);
      this.labelRenderer = new libs.CSS2DRenderer();
      labelsEl.appendChild(this.labelRenderer.domElement);

      const scene = (this.scene = new THREE.Scene());
      scene.fog = new THREE.Fog(0x0a0f1d, 6000, 14000);
      this.camera = new THREE.PerspectiveCamera(38, 1, 8, 30000);
      this.controls = new libs.OrbitControls(this.camera, renderer.domElement);
      this.controls.enableDamping = true;
      this.controls.dampingFactor = 0.08;
      this.controls.maxDistance = 9000;
      this.controls.minDistance = 60;
      // Once the user moves the camera, a change of layout no longer refits the view
      this.controls.addEventListener('start', () => {
        this.preset = null;
      });

      scene.add(new THREE.HemisphereLight(0xdbeafe, 0x1e293b, 2.0));
      const sun = new THREE.DirectionalLight(0xffffff, 2.2);
      sun.position.set(1500, 2500, 3000);
      scene.add(sun);
      const fill = new THREE.DirectionalLight(0x93c5fd, 0.6);
      fill.position.set(-2000, -500, 1500);
      scene.add(fill);

      this.buildPath();
      this.buildEarth();
      this.buildWell();
      this.buildSurface();
      this.buildMarkers();
      this.buildLabels();
      this.buildParticles();

      this.raycaster = new THREE.Raycaster();
      this.pointer = new THREE.Vector2();
      this.bindPointer();
      this.resize();
      window.addEventListener('resize', () => this.resize());
      this.flyTo('overview', 0);
    }

    // --- The trajectory ---------------------------------------------------------------------------------------------
    buildPath() {
      const { md, tvd } = MWT.W.survey;
      const x = [0];
      for (let k = 1; k < md.length; k++) {
        const dmd = md[k] - md[k - 1];
        const dtvd = tvd[k] - tvd[k - 1];
        x.push(x[k - 1] + Math.sqrt(Math.max(dmd * dmd - dtvd * dtvd, 0)));
      }
      this.stations = { md, tvd, x };
      const L = (this.L = MWT.W.L);
      const n = Math.ceil(L / STEP) + 1;
      this.pathN = n;
      const P = (this.P = new Float32Array(3 * n));
      const T = (this.T = new Float32Array(2 * n)); // Unit tangent, up the well
      for (let k = 0; k < n; k++) {
        const s = Math.min(L, k * STEP);
        const p = this.xyAtMD(L - s);
        P[3 * k] = p[0];
        P[3 * k + 1] = p[1];
        P[3 * k + 2] = 0;
      }
      for (let k = 0; k < n; k++) {
        const a = Math.max(0, k - 1);
        const b = Math.min(n - 1, k + 1);
        const dx = P[3 * b] - P[3 * a];
        const dy = P[3 * b + 1] - P[3 * a + 1];
        const l = Math.hypot(dx, dy) || 1;
        T[2 * k] = dx / l;
        T[2 * k + 1] = dy / l;
      }
      const THREE = this.THREE;
      const self = this;
      class PathCurve extends THREE.Curve {
        constructor(s0 = 0, s1 = L) {
          super();
          this.s0 = s0;
          this.s1 = s1;
        }
        getPoint(t, target = new THREE.Vector3()) {
          const p = self.xyAtMD(L - (this.s0 + t * (this.s1 - this.s0)));
          return target.set(p[0], p[1], 0);
        }
      }
      this.PathCurve = PathCurve;
    }

    xyAtMD(m) {
      const { md, tvd, x } = this.stations;
      let k = 1;
      while (k < md.length - 1 && md[k] < m) k++;
      const f = Math.min(1, Math.max(0, (m - md[k - 1]) / (md[k] - md[k - 1])));
      return [x[k - 1] + f * (x[k] - x[k - 1]), -(tvd[k - 1] + f * (tvd[k] - tvd[k - 1]))];
    }

    // Position, tangent and in-plane normal at s (m from the bottomhole)
    frameAt(s) {
      const k = Math.min(this.pathN - 1, Math.max(0, Math.round(s / STEP)));
      const p = this.xyAtMD(this.L - Math.min(this.L, Math.max(0, s)));
      const tx = this.T[2 * k];
      const ty = this.T[2 * k + 1];
      const V = this.THREE.Vector3;
      return { p: new V(p[0], p[1], 0), t: new V(tx, ty, 0), n: new V(ty, -tx, 0) };
    }

    // An object's quaternion that turns +y (cylinders) or +z (tori) to the path's tangent at s
    orient(obj, s, axis = 'y') {
      const f = this.frameAt(s);
      const from = axis === 'y' ? new this.THREE.Vector3(0, 1, 0) : new this.THREE.Vector3(0, 0, 1);
      obj.quaternion.setFromUnitVectors(from, f.t);
      obj.position.copy(f.p);
      return f;
    }

    // --- Rock ----------------------------------------------------------------------------------------------------
    buildEarth() {
      const THREE = this.THREE;
      const group = (this.earth = new THREE.Group());
      const x0 = -1050;
      const x1 = 2150;
      const z0 = -900;
      const depth = FACE_Z - z0;
      for (const [top, bot, kind, color, name] of LAYERS) {
        const h = bot - top;
        const box = new THREE.Mesh(
          new THREE.BoxGeometry(x1 - x0, h, depth),
          new THREE.MeshStandardMaterial({ color, roughness: 0.95 })
        );
        box.position.set((x0 + x1) / 2, -(top + h / 2), z0 + depth / 2);
        group.add(box);
        const tex = patternTexture(THREE, kind, color);
        tex.repeat.set((x1 - x0) / 140, h / 140);
        const face = new THREE.Mesh(
          new THREE.PlaneGeometry(x1 - x0, h),
          new THREE.MeshStandardMaterial({ map: tex, roughness: 0.9, emissive: color, emissiveIntensity: 0.18 })
        );
        face.position.set((x0 + x1) / 2, -(top + h / 2), FACE_Z + 0.5);
        group.add(face);
        if (kind === 'res') {
          this.parts.reservoir = [face, box];
          face.userData.part = 'reservoir';
        } else face.userData.part = 'rock';
        face.userData.layer = name;
      }
      // Ground on top of the block
      const ground = new THREE.Mesh(
        new THREE.BoxGeometry(x1 - x0, 8, depth),
        new THREE.MeshStandardMaterial({ color: '#3d4a2f', roughness: 1 })
      );
      ground.position.set((x0 + x1) / 2, -4 + 0.5, z0 + depth / 2);
      group.add(ground);
      this.scene.add(group);

      // The rock's temperature on the cut face (shown in the chapter on heat)
      const T_r = MWT.D.base.T_r;
      const T_s = MWT.D.base.T_s;
      const geoGeom = new THREE.PlaneGeometry(x1 - x0, 2600, 1, 52);
      const pos = geoGeom.attributes.position;
      const cols = [];
      const col = new THREE.Color();
      for (let k = 0; k < pos.count; k++) {
        const tvd = 1300 - pos.getY(k);
        const T = T_s + (T_r - T_s) * (tvd / MWT.TVD_BH);
        const rgb = MWT.cmap('inferno', (T - T_s) / (T_r + 10 - T_s));
        col.setRGB(rgb[0], rgb[1], rgb[2], THREE.SRGBColorSpace);
        cols.push(col.r, col.g, col.b);
      }
      geoGeom.setAttribute('color', new THREE.Float32BufferAttribute(cols, 3));
      this.geotherm = new THREE.Mesh(
        geoGeom,
        new THREE.MeshBasicMaterial({
          vertexColors: true, transparent: true, opacity: 0.72, depthWrite: false,
          polygonOffset: true, polygonOffsetFactor: -2, polygonOffsetUnits: -2,
        })
      );
      this.geotherm.position.set((x0 + x1) / 2, -1300, FACE_Z + 3);
      this.geotherm.visible = false;
      this.scene.add(this.geotherm);
      this.parts.earth = [this.geotherm];

      // Depth ruler, on the cut face to the left of the well, where the overview shows it
      const ruler = new THREE.Group();
      const lineMat = new THREE.LineBasicMaterial({ color: 0x94a3b8 });
      const rx = -640;
      const pts = [new THREE.Vector3(rx, 0, FACE_Z + 4), new THREE.Vector3(rx, -2500, FACE_Z + 4)];
      for (let d = 0; d <= 2500; d += 250) {
        const w = d % 500 === 0 ? 30 : 15;
        pts.push(new THREE.Vector3(rx, -d, FACE_Z + 4), new THREE.Vector3(rx + w, -d, FACE_Z + 4));
      }
      const rg = new THREE.BufferGeometry().setFromPoints(pts);
      ruler.add(new THREE.LineSegments(rg, lineMat));
      this.scene.add(ruler);
      this.ruler = { x: rx };
      this.earthX = [x0, x1];
    }

    // --- Casing, tubing, valve, packer, perforations ------------------------------------------------------------
    buildWell() {
      const THREE = this.THREE;
      const L = this.L;
      const curve = new this.PathCurve(0, L);
      this.tubSeg = 700;
      this.tubRad = 20;
      const tubGeom = new THREE.TubeGeometry(curve, this.tubSeg, R_TUB, this.tubRad, false);
      const n = tubGeom.attributes.position.count;
      tubGeom.setAttribute('color', new THREE.Float32BufferAttribute(new Float32Array(3 * n).fill(0.6), 3));
      this.tubMat = new THREE.MeshStandardMaterial({
        vertexColors: true,
        roughness: 0.42,
        metalness: 0.05,
        transparent: true,
        opacity: 1,
        emissive: 0x000000,
      });
      this.tubing = new THREE.Mesh(tubGeom, this.tubMat);
      this.tubing.userData.part = 'tubing';
      this.tubing.renderOrder = 2;
      this.scene.add(this.tubing);
      this.parts.tubing = [this.tubing];

      const casGeom = new THREE.TubeGeometry(curve, 400, R_CAS, 28, false);
      this.casing = new THREE.Mesh(
        casGeom,
        new THREE.MeshStandardMaterial({
          color: 0xa5b4c8,
          metalness: 0.5,
          roughness: 0.35,
          transparent: true,
          opacity: 0.16,
          depthWrite: false,
          side: THREE.DoubleSide,
        })
      );
      this.casing.renderOrder = 3;
      this.scene.add(this.casing);
      this.parts.casing = [this.casing];

      // Gas-lift valve: a mandrel on the tubing
      const sValve = (this.sValve = L - MWT.W.injection_md);
      const valve = new THREE.Mesh(
        new THREE.CapsuleGeometry(5.5, 34, 6, 12),
        new THREE.MeshStandardMaterial({ color: 0x22d3ee, emissive: 0x0e7490, emissiveIntensity: 0.6, roughness: 0.3 })
      );
      const fv = this.orient(valve, sValve, 'y');
      valve.position.addScaledVector(fv.n, R_TUB + 4);
      valve.userData.part = 'valve';
      this.scene.add(valve);
      this.valve = valve;
      this.parts.valve = [valve];

      // Packer: a seal between tubing and casing above the perforations
      const sPacker = (this.sPacker = L - 2480);
      const packer = new THREE.Mesh(
        new THREE.LatheGeometry(
          [
            new THREE.Vector2(R_TUB + 0.5, -14),
            new THREE.Vector2(R_CAS - 0.5, -14),
            new THREE.Vector2(R_CAS - 0.5, 14),
            new THREE.Vector2(R_TUB + 0.5, 14),
            new THREE.Vector2(R_TUB + 0.5, -14),
          ],
          28
        ),
        new THREE.MeshStandardMaterial({ color: 0x1f2937, emissive: 0x111827, roughness: 0.7 })
      );
      this.orient(packer, sPacker, 'y');
      packer.userData.part = 'packer';
      this.scene.add(packer);
      this.parts.packer = [packer];

      // Perforations: tunnels from the casing into the reservoir
      const perfMat = new THREE.MeshStandardMaterial({ color: 0xf59e0b, emissive: 0x92400e, emissiveIntensity: 0.8 });
      const perfGroup = new THREE.Group();
      for (let s = 12; s < 132; s += 12) {
        for (const side of [1, -1]) {
          const m = new THREE.Mesh(new THREE.CylinderGeometry(2.2, 3.5, 58, 8), perfMat);
          const f = this.frameAt(s);
          m.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), f.n.clone().multiplyScalar(side));
          m.position.copy(f.p).addScaledVector(f.n, side * (R_CAS + 27));
          m.userData.part = 'perforations';
          perfGroup.add(m);
        }
      }
      this.scene.add(perfGroup);
      this.parts.perforations = perfGroup.children;

      // Survey stations (chapter on the trajectory)
      const st = this.stations;
      this.surveyDots = new THREE.Group();
      const dotMat = new THREE.MeshBasicMaterial({ color: 0xfde68a });
      for (let k = 0; k < st.md.length; k++) {
        const d = new THREE.Mesh(new THREE.SphereGeometry(9, 12, 10), dotMat);
        d.position.set(st.x[k], -st.tvd[k], R_CAS + 6);
        this.surveyDots.add(d);
      }
      this.surveyDots.visible = false;
      this.scene.add(this.surveyDots);
      this.parts.path = [this.surveyDots];
    }

    // --- Surface equipment ---------------------------------------------------------------------------------------
    buildSurface() {
      const THREE = this.THREE;
      const steel = new THREE.MeshStandardMaterial({ color: 0x8a96a8, metalness: 0.6, roughness: 0.35 });
      const red = new THREE.MeshStandardMaterial({ color: 0xb91c1c, metalness: 0.3, roughness: 0.45 });
      const g = new THREE.Group();
      const add = (geom, mat, x, y, z = 0, part = 'wellhead') => {
        const m = new THREE.Mesh(geom, mat);
        m.position.set(x, y, z);
        m.userData.part = part;
        g.add(m);
        (this.parts[part] = this.parts[part] || []).push(m);
        return m;
      };
      // Pad
      add(new THREE.BoxGeometry(980, 8, 300), new THREE.MeshStandardMaterial({ color: 0x475569, roughness: 0.9 }),
        -200, -3.5, 10, 'pad');
      // Wellhead ("Christmas tree")
      add(new THREE.CylinderGeometry(34, 36, 24, 32), steel, 0, 12);
      add(new THREE.CylinderGeometry(27, 27, 20, 32), steel, 0, 34);
      add(new THREE.BoxGeometry(44, 36, 44), red, 0, 62);
      add(new THREE.CylinderGeometry(20, 20, 30, 24), steel, 0, VALVE_Y);
      add(new THREE.BoxGeometry(38, 30, 38), red, 0, 125);
      add(new THREE.CylinderGeometry(13, 13, 18, 20), steel, 0, 149);
      for (const z of [-30, 30]) {
        const hw = add(new THREE.TorusGeometry(13, 2.6, 8, 24), steel, 0, 62, z);
        hw.rotation.y = 0;
      }
      // Wing outlet to the choke
      const wing = add(new THREE.CylinderGeometry(9, 9, 90, 16), steel, -65, VALVE_Y);
      wing.rotation.z = Math.PI / 2;
      // Choke, with a handwheel that turns with the opening
      const chokeMat = new THREE.MeshStandardMaterial({ color: 0xd97706, metalness: 0.4, roughness: 0.4 });
      add(new THREE.BoxGeometry(44, 40, 40), chokeMat, -132, VALVE_Y, 0, 'choke');
      add(new THREE.CylinderGeometry(10, 10, 34, 16), chokeMat, -132, VALVE_Y + 36, 0, 'choke');
      this.chokeWheel = add(new THREE.TorusGeometry(17, 3, 8, 28), chokeMat, -132, VALVE_Y + 55, 0, 'choke');
      this.chokeWheel.rotation.x = Math.PI / 2;
      const spoke = add(new THREE.BoxGeometry(34, 3, 3), chokeMat, 0, 0, 0, 'choke');
      g.remove(spoke);
      this.chokeWheel.add(spoke);
      spoke.position.set(0, 0, 0);
      // Flowline and separator
      const fl = add(new THREE.CylinderGeometry(8, 8, 260, 16), steel, -284, VALVE_Y, 0, 'flowline');
      fl.rotation.z = Math.PI / 2;
      const sepMat = new THREE.MeshStandardMaterial({ color: 0x9ca3af, metalness: 0.55, roughness: 0.3 });
      const sep = add(new THREE.CapsuleGeometry(50, 170, 8, 24), sepMat, -520, 75, 0, 'separator');
      sep.rotation.z = Math.PI / 2;
      for (const x of [-580, -460]) add(new THREE.BoxGeometry(14, 30, 60), steel, x, 12, 0, 'separator');
      add(new THREE.CylinderGeometry(7, 7, 90, 12), steel, -480, 165, 0, 'separator'); // Gas out
      add(new THREE.CylinderGeometry(7, 7, 70, 12), steel, -610, 30, 0, 'separator'); // Liquid out
      // Lift-gas compressor and its line to the casing head
      const comp = new THREE.MeshStandardMaterial({ color: 0x0f766e, metalness: 0.3, roughness: 0.5 });
      add(new THREE.BoxGeometry(90, 60, 70), comp, 215, 30, 0, 'compressor');
      add(new THREE.CylinderGeometry(22, 22, 72, 20), comp, 215, 72, 0, 'compressor').rotation.x = Math.PI / 2;
      const lg = add(new THREE.CylinderGeometry(7, 7, 140, 12), steel, 100, 12, 0, 'compressor');
      lg.rotation.z = Math.PI / 2;
      this.scene.add(g);
    }

    // --- Hover and selection markers, grid points, cell highlight -----------------------------------------------
    buildMarkers() {
      const THREE = this.THREE;
      this.hoverRing = new THREE.Mesh(
        new THREE.TorusGeometry(R_TUB * 1.7, 2.4, 10, 48),
        new THREE.MeshBasicMaterial({ color: 0xfde68a })
      );
      this.hoverRing.visible = false;
      this.scene.add(this.hoverRing);
      this.selRing = new THREE.Mesh(
        new THREE.TorusGeometry(R_TUB * 2.0, 3.2, 10, 48),
        new THREE.MeshBasicMaterial({ color: 0x38bdf8 })
      );
      this.selRing.visible = false;
      this.scene.add(this.selRing);

      this.gridGroup = new THREE.Group();
      const ringGeom = new THREE.TorusGeometry(R_TUB * 1.3, 1.3, 6, 32);
      const ringMat = new THREE.MeshBasicMaterial({ color: 0xffffff, transparent: true, opacity: 0.55 });
      this.gridRings = [];
      for (let i = 0; i <= MWT.N; i++) {
        const r = new THREE.Mesh(ringGeom, ringMat);
        this.orient(r, MWT.S[i], 'z');
        this.gridGroup.add(r);
        this.gridRings.push(r);
      }
      this.gridGroup.visible = false;
      this.scene.add(this.gridGroup);
      this.parts.grid = [this.gridGroup];
      this.cellMesh = null;
    }

    showCell(i) {
      const THREE = this.THREE;
      if (this.cellMesh) {
        this.scene.remove(this.cellMesh);
        this.cellMesh.geometry.dispose();
        this.cellMesh = null;
      }
      if (i === null || i < 1) return;
      const geom = new THREE.TubeGeometry(new this.PathCurve(MWT.S[i - 1], MWT.S[i]), 12, R_TUB * 1.45, 24, false);
      this.cellMesh = new THREE.Mesh(
        geom,
        new THREE.MeshBasicMaterial({ color: 0x38bdf8, transparent: true, opacity: 0.22, depthWrite: false })
      );
      this.cellMesh.renderOrder = 4;
      this.scene.add(this.cellMesh);
    }

    // --- Labels ----------------------------------------------------------------------------------------------------
    // A label at pos. With a side (up, down, left or right), the label sits beside the point, at a fixed distance on
    // the screen, with a leader line to a dot at the point, so that labels stay apart at every zoom
    label(keyName, html, pos, cls = '', side = null) {
      const el = document.createElement('div');
      el.className = `lbl ${cls}`;
      el.innerHTML = html;
      let root = el;
      if (side) {
        root = document.createElement('div');
        root.className = `anchor ${side}`;
        root.appendChild(el);
      }
      const obj = new this.CSS2DObject(root);
      obj.position.copy(pos);
      obj.userData.lbl = el;
      this.scene.add(obj);
      this.labels[keyName] = obj;
      return obj;
    }

    buildLabels() {
      const V = this.THREE.Vector3;
      const L = this.L;
      const at = (s, off = 0, dy = 0) => {
        const f = this.frameAt(s);
        return f.p.clone().addScaledVector(f.n, off).add(new V(0, dy, 0));
      };
      this.label('reservoir', 'Reservoir <small>porous rock with oil, water and gas</small>', new V(1150, -2250, FACE_Z + 2), '', 'down2');
      this.label('bottomhole', 'Bottomhole <small>point 0</small>', at(0), '', 'down');
      this.label('perforations', 'Perforations', at(60, R_CAS), '', 'right');
      this.label('packer', 'Packer', at(this.sPacker, -R_CAS), '', 'left');
      this.label('valve', 'Gas-lift valve <small>1700 m MD</small>', at(this.sValve, -R_CAS), '', 'left');
      this.label('tubing', 'Production tubing', at(1250, -R_TUB), '', 'left');
      this.label('casing', 'Casing <small>(glass-like here)</small>', at(2150, -R_CAS), '', 'left');
      this.label('annulus', 'Annulus <small>lift gas flows down</small>', at(1900, -(R_TUB + R_CAS) / 2), '', 'left');
      this.label('wellhead', 'Wellhead <small>point N</small>', new V(0, 150, 0), '', 'up');
      this.label('choke', 'Choke', new V(-132, 128, 0), '', 'up2');
      this.label('separator', 'Separator <small>p<sub>s</sub></small>', new V(-520, 150, 0), '', 'up');
      this.label('compressor', 'Lift-gas compressor', new V(215, 95, 0), '', 'right');
      this.label('kickoff', 'Kick-off: the bend starts <small>600 m</small>', at(L - 600, R_CAS), '', 'right');
      this.label('hold', 'Hold at 45°', at(L - 1600, R_CAS), '', 'right');
      this.label('survey', 'Survey stations', at(L - 900, R_CAS), '', 'right');
      for (let d = 500; d <= 2500; d += 500) {
        this.label(`tick${d}`, `${d} m`, new V(this.ruler.x + 70, -d, 0), 'tick');
      }
      this.label('tvdaxis', 'TVD', new V(this.ruler.x - 70, 0, 0), 'tick');
      for (const [top, bot, , , name] of LAYERS) {
        this.label(`layer:${name}`, name, new V(-300, -(top + bot) / 2, FACE_Z + 2), 'tick');
      }
      const T_r = MWT.D.base.T_r - MWT.T0;
      const T_s = MWT.D.base.T_s - MWT.T0;
      for (const d of [0, 1000, 2000]) {
        const T = T_s + (T_r - T_s) * (d / MWT.TVD_BH);
        this.label(`geo${d}`, `rock ${T.toFixed(0)} °C`, new V(this.ruler.x + 70, -d - (d ? 95 : 70), 0), 'tick geo');
      }
      this.label('point0', 'point 0', at(0, R_TUB), '', 'right');
      this.label('pointN', `point N = ${MWT.N}`, at(L, R_TUB, -20), '', 'right');
      this.label('cell', 'cell i', at(L / 2, R_CAS), '', 'right');
    }

    setLabels(show, hot = []) {
      const always = ['tvdaxis', 'tick500', 'tick1000', 'tick1500', 'tick2000', 'tick2500'];
      for (const [k, obj] of Object.entries(this.labels)) {
        const on = this.labelsOn && (show === 'all' || show.includes(k) || always.includes(k) ||
          (k.startsWith('layer:') && show.includes('layers')) || (k.startsWith('geo') && show.includes('geo')));
        obj.visible = on;
        obj.element.style.display = on ? '' : 'none';
        obj.userData.lbl.classList.toggle('hot', hot.includes(k));
      }
      this._labelShow = show;
      this._labelHot = hot;
    }

    setLabelsOn(on) {
      this.labelsOn = on;
      this.setLabels(this._labelShow || [], this._labelHot || []);
    }

    // --- Flow particles -------------------------------------------------------------------------------------------
    pointsMaterial(color, size, opacity = 1, depthTest = true) {
      const THREE = this.THREE;
      return new THREE.ShaderMaterial({
        transparent: true,
        depthWrite: false,
        depthTest,
        uniforms: {
          uColor: { value: new THREE.Color(color) },
          uPx: { value: 500 },
          uSize: { value: size },
          uOpacity: { value: opacity },
        },
        vertexShader: `
          attribute float aVis;
          uniform float uPx;
          uniform float uSize;
          varying float vVis;
          varying float vFade;
          void main() {
            vVis = aVis;
            vec4 mv = modelViewMatrix * vec4(position, 1.0);
            gl_Position = projectionMatrix * mv;
            float px = uSize * uPx / -mv.z;
            // Seen from afar the dots fade, so that the tubing's colour shows through
            vFade = clamp(px / 4.0, 0.25, 1.0);
            gl_PointSize = aVis > 0.5 ? max(1.5, px) : 0.0;
          }`,
        fragmentShader: `
          uniform vec3 uColor;
          uniform float uOpacity;
          varying float vVis;
          varying float vFade;
          void main() {
            if (vVis < 0.5) discard;
            vec2 c = gl_PointCoord - 0.5;
            float d = length(c);
            if (d > 0.5) discard;
            float a = smoothstep(0.5, 0.32, d) * uOpacity * vFade;
            vec3 col = uColor * (0.85 + 0.5 * (0.32 - d));
            gl_FragColor = vec4(col, a);
          }`,
      });
    }

    makePoints(n, color, size, opacity, depthTest = true) {
      const THREE = this.THREE;
      const geom = new THREE.BufferGeometry();
      geom.setAttribute('position', new THREE.BufferAttribute(new Float32Array(3 * n), 3));
      geom.setAttribute('aVis', new THREE.BufferAttribute(new Float32Array(n), 1));
      const pts = new THREE.Points(geom, this.pointsMaterial(color, size, opacity, depthTest));
      pts.frustumCulled = false;
      pts.renderOrder = 5;
      this.scene.add(pts);
      return {
        pts,
        n,
        s: new Float32Array(n),
        r: new Float32Array(n),
        phi: new Float32Array(n),
        q: new Float32Array(n),
        x: new Float32Array(n),
        y: new Float32Array(n),
        tx: new Float32Array(n),
        ty: new Float32Array(n),
      };
    }

    buildParticles() {
      // Drawn over the opaque tubing (no depth test): the tubing is an X-ray view of the flow
      this.gas = this.makePoints(3600, 0xffffff, 4.6, 0.9, false);
      this.liq = this.makePoints(1800, 0xf59e0b, 4.2, 0.95, false);
      this.lift = this.makePoints(600, 0x67e8f9, 4.6, 0.9, false);
      this.inflow = this.makePoints(450, 0xfbbf24, 7, 0.85);
      for (const P of [this.gas, this.liq]) {
        for (let k = 0; k < P.n; k++) {
          P.s[k] = Math.random() * this.L;
          P.r[k] = Math.sqrt(Math.random()) * R_TUB * 0.82;
          P.phi[k] = Math.random() * 2 * Math.PI;
          P.q[k] = Math.random();
        }
      }
      const sv = this.sValve;
      for (let k = 0; k < this.lift.n; k++) {
        this.lift.s[k] = sv + Math.random() * (this.L - sv);
        this.lift.r[k] = R_TUB + 2 + Math.random() * (R_CAS - R_TUB - 4);
        this.lift.phi[k] = Math.random() * 2 * Math.PI;
        this.lift.q[k] = Math.random();
      }
      for (let k = 0; k < this.inflow.n; k++) this.respawnInflow(k, true);
      this.profile = null;
    }

    respawnInflow(k, anywhere = false) {
      const P = this.inflow;
      // A point in the reservoir's slice of the cut face, around the perforated interval
      const s = 10 + Math.random() * 120;
      const f = this.frameAt(s);
      const side = Math.random() < 0.5 ? 1 : -1;
      const dist = R_CAS + 30 + (anywhere ? Math.random() : 0.7 + 0.3 * Math.random()) * 420;
      const x = f.p.x + side * f.n.x * dist + (Math.random() - 0.5) * 200;
      let y = f.p.y + side * f.n.y * dist;
      y = Math.max(-2255, Math.min(-2065, y));
      P.x[k] = x;
      P.y[k] = y;
      P.s[k] = s;
      P.tx[k] = f.p.x;
      P.ty[k] = f.p.y;
      P.q[k] = Math.random();
      P.phi[k] = FACE_Z + 4 + Math.random() * 6;
    }

    // The flow along the path, sampled every STEP m, from the root's grid points
    setRoot(root) {
      this.root = root;
      const n = this.pathN;
      if (!root) {
        this.profile = null;
        return;
      }
      const vg = new Float32Array(n);
      const vl = new Float32Array(n);
      const qg = new Float32Array(n);
      const ql = new Float32Array(n);
      let mg = 0;
      let ml = 0;
      const d = MWT.derive(root);
      for (let k = 0; k < n; k++) {
        const s = Math.min(this.L, k * STEP);
        vg[k] = MWT.atS(root.vg, s);
        vl[k] = MWT.atS(root.vl, s);
        qg[k] = MWT.atS(d.vsg, s); // Gas dots appear in proportion to the gas's volume flux
        ql[k] = MWT.atS(d.vsl, s);
        mg = Math.max(mg, qg[k]);
        ml = Math.max(ml, ql[k]);
      }
      for (let k = 0; k < n; k++) {
        qg[k] /= mg;
        ql[k] /= ml;
      }
      this.profile = { vg, vl, qg, ql };
      this.w_res = root.w_res;
    }

    setLift(w_lg) {
      this.w_lg = w_lg;
      const on = w_lg > 0;
      this.valve.material.emissiveIntensity = on ? 1.4 : 0.2;
    }

    setChoke(u) {
      if (this.chokeWheel) this.chokeWheel.rotation.z = u * Math.PI * 3;
    }

    updateParticles(dt) {
      const prof = this.profile;
      const flowing = this.flowOn && prof;
      this.gas.pts.visible = this.liq.pts.visible = !!flowing;
      this.inflow.pts.visible = !!flowing;
      this.lift.pts.visible = this.flowOn && this.w_lg > 0;
      const L = this.L;
      const P = this.P;
      const T = this.T;
      const lapse = this.lapse;
      if (flowing) {
        for (const [G, v, q] of [[this.gas, prof.vg, prof.qg], [this.liq, prof.vl, prof.ql]]) {
          const pos = G.pts.geometry.attributes.position.array;
          const vis = G.pts.geometry.attributes.aVis.array;
          for (let k = 0; k < G.n; k++) {
            let j = Math.min(this.pathN - 1, Math.round(G.s[k] / STEP));
            G.s[k] += v[j] * dt * lapse;
            if (!(G.s[k] >= 0 && G.s[k] < L)) {
              G.s[k] = ((G.s[k] % L) + L) % L || 0;
              G.q[k] = Math.random();
            }
            j = Math.min(this.pathN - 1, Math.round(G.s[k] / STEP));
            const tx = T[2 * j];
            const ty = T[2 * j + 1];
            const c = G.r[k] * Math.cos(G.phi[k]);
            const frac = (G.s[k] - j * STEP) / STEP;
            pos[3 * k] = P[3 * j] + frac * STEP * tx + c * ty;
            pos[3 * k + 1] = P[3 * j + 1] + frac * STEP * ty - c * tx;
            pos[3 * k + 2] = G.r[k] * Math.sin(G.phi[k]);
            // Dots enter at a fixed rate and move at the local velocity, so their density goes as 1/v; showing a
            // share proportional to the superficial velocity makes the density of visible dots follow the phase's
            // volume fraction
            vis[k] = G.q[k] < q[j] ? 1 : 0;
          }
          G.pts.geometry.attributes.position.needsUpdate = true;
          G.pts.geometry.attributes.aVis.needsUpdate = true;
        }
        // Reservoir fluid converging on the perforations, faster as it nears the well (radial flow)
        const I = this.inflow;
        const pos = I.pts.geometry.attributes.position.array;
        const vis = I.pts.geometry.attributes.aVis.array;
        const share = Math.min(1, (this.w_res || 0) / 18);
        for (let k = 0; k < I.n; k++) {
          const dx = I.tx[k] - I.x[k];
          const dy = I.ty[k] - I.y[k];
          const dist = Math.hypot(dx, dy);
          if (dist < R_CAS + 4) {
            this.respawnInflow(k);
            continue;
          }
          const speed = (share * 2600 * (lapse / 40)) / Math.max(dist, 40);
          I.x[k] += (dx / dist) * speed * dt * 10;
          I.y[k] += (dy / dist) * speed * dt * 10;
          pos[3 * k] = I.x[k];
          pos[3 * k + 1] = I.y[k];
          pos[3 * k + 2] = I.phi[k];
          vis[k] = I.q[k] < share ? 1 : 0;
        }
        I.pts.geometry.attributes.position.needsUpdate = true;
        I.pts.geometry.attributes.aVis.needsUpdate = true;
      }
      if (this.lift.pts.visible) {
        const G = this.lift;
        const pos = G.pts.geometry.attributes.position.array;
        const vis = G.pts.geometry.attributes.aVis.array;
        const share = Math.min(1, 0.2 + this.w_lg / 4);
        const sv = this.sValve;
        for (let k = 0; k < G.n; k++) {
          G.s[k] -= 5 * dt * lapse;
          if (G.s[k] < sv) G.s[k] += L - sv;
          const j = Math.min(this.pathN - 1, Math.round(G.s[k] / STEP));
          const c = G.r[k] * Math.cos(G.phi[k]);
          pos[3 * k] = P[3 * j] + c * T[2 * j + 1];
          pos[3 * k + 1] = P[3 * j + 1] - c * T[2 * j];
          pos[3 * k + 2] = G.r[k] * Math.sin(G.phi[k]);
          vis[k] = G.q[k] < share ? 1 : 0;
        }
        G.pts.geometry.attributes.position.needsUpdate = true;
        G.pts.geometry.attributes.aVis.needsUpdate = true;
      }
    }

    // --- Tubing colours -------------------------------------------------------------------------------------------
    colorTubing(root, v) {
      const THREE = this.THREE;
      const col = this.tubing.geometry.attributes.color;
      const segs = this.tubSeg;
      const rad = this.tubRad;
      const c = new THREE.Color();
      let values = null;
      if (root && !v.categorical) values = v.get(root, MWT.derive(root));
      for (let j = 0; j <= segs; j++) {
        const s = (j / segs) * this.L;
        let rgb;
        if (!root) rgb = [0.32, 0.36, 0.42];
        else if (v.categorical) {
          const i = Math.min(MWT.N, Math.max(0, Math.round((s / this.L) * MWT.N)));
          const i0 = Math.min(MWT.N - 1, Math.floor((s / this.L) * MWT.N));
          const f = (s / this.L) * MWT.N - i0;
          const pa = root.probs[i0];
          const pb = root.probs[i0 + 1];
          rgb = MWT.regimeColor(pa.map((x, k) => x + f * (pb[k] - x)));
          void i;
        } else {
          const x = MWT.atS(values, s);
          rgb = MWT.cmap(v.map, (x - v.range[0]) / (v.range[1] - v.range[0]));
        }
        c.setRGB(rgb[0], rgb[1], rgb[2], THREE.SRGBColorSpace);
        for (let i = 0; i <= rad; i++) {
          const o = 3 * (j * (rad + 1) + i);
          col.array[o] = c.r;
          col.array[o + 1] = c.g;
          col.array[o + 2] = c.b;
        }
      }
      col.needsUpdate = true;
    }

    setFlow(on) {
      this.flowOn = on;
    }

    // --- Highlighting parts -------------------------------------------------------------------------------------------
    highlight(part) {
      for (const [k, meshes] of Object.entries(this.parts)) {
        for (const m of meshes) {
          if (!m.material || !m.material.emissive) continue;
          if (m.userData.baseEmissive === undefined) {
            m.userData.baseEmissive = m.material.emissive.getHex();
            m.userData.baseIntensity = m.material.emissiveIntensity;
          }
          const on = part && (k === part || (part === 'wellhead' && k === 'flowline'));
          m.material.emissive.setHex(on ? 0x0ea5e9 : m.userData.baseEmissive);
          m.material.emissiveIntensity = on ? 0.9 : m.userData.baseIntensity;
        }
      }
      this.highlighted = part;
      this.geotherm.visible = this.geothermOn || part === 'earth';
      this.surveyDots.visible = this.surveyOn || part === 'path';
      this.gridGroup.visible = this.gridOn || part === 'grid';
    }

    // --- Camera ---------------------------------------------------------------------------------------------------
    presets() {
      const at = (s) => this.frameAt(s).p;
      const L = this.L;
      // Each view: the point to look at, a box (width, height in m) to fit in the free part of the window, and the
      // camera's azimuth and elevation (rad)
      return {
        overview: { target: [560, -1130, 0], box: [2500, 2450], az: 0.2, el: 0.08 },
        trajectory: { target: [520, -1100, 0], box: [2400, 2350], az: 0.0, el: 0.02 },
        surface: { target: [-90, 80, 0], box: [1300, 360], az: -0.3, el: 0.32 },
        top: { target: [at(L - 330).x, at(L - 330).y, 0], box: [650, 750], az: 0.45, el: 0.18 },
        mid: { target: [at(1250).x, at(1250).y, 0], box: [1100, 1100], az: 0.5, el: 0.16 },
        valve: { target: [at(this.sValve).x, at(this.sValve).y, 0], box: [650, 650], az: 0.45, el: 0.2 },
        bottom: { target: [at(60).x - 40, at(60).y + 20, 0], box: [700, 600], az: 0.35, el: 0.15 },
        reservoir: { target: [1150, -2130, 0], box: [1500, 650], az: 0.15, el: 0.18 },
        cells: { target: [at(L / 2).x, at(L / 2).y, 0], box: [380, 380], az: 0.55, el: 0.3 },
        heat: { target: [420, -1120, 0], box: [2900, 2500], az: 0.04, el: 0.04 },
      };
    }

    // Fly again to the last preset when the free area changes, unless the user has moved the camera since
    refit(duration = 0.6) {
      if (this.preset) this.flyTo(this.preset, duration);
    }

    flyTo(name, duration = 1.4) {
      this.preset = name;
      const pr = this.presets()[name] || this.presets().overview;
      const V = this.THREE.Vector3;
      const target = new V(...pr.target);
      // The distance at which the box fills the free part of the window, between the panels
      const h = window.innerHeight;
      const fw = Math.max(200, window.innerWidth - this.frame.left - this.frame.right);
      const fh = Math.max(200, h - 130);
      const tan = Math.tan((this.camera.fov * Math.PI) / 360);
      const dist = (Math.max(pr.box[0] / fw, pr.box[1] / fh) * h) / (2 * tan) * 1.05;
      const pos = new V(
        target.x + dist * Math.sin(pr.az) * Math.cos(pr.el),
        target.y + dist * Math.sin(pr.el),
        target.z + dist * Math.cos(pr.az) * Math.cos(pr.el)
      );
      if (!duration) {
        this.controls.target.copy(target);
        this.camera.position.copy(pos);
        this.controls.update();
        return;
      }
      this.anim = {
        t: 0,
        duration,
        fromT: this.controls.target.clone(),
        fromP: this.camera.position.clone(),
        toT: target,
        toP: pos,
      };
    }

    stepCamera(dt) {
      const a = this.anim;
      if (!a) return;
      a.t = Math.min(1, a.t + dt / a.duration);
      const e = a.t < 0.5 ? 4 * a.t ** 3 : 1 - (-2 * a.t + 2) ** 3 / 2;
      this.controls.target.lerpVectors(a.fromT, a.toT, e);
      this.camera.position.lerpVectors(a.fromP, a.toP, e);
      if (a.t >= 1) this.anim = null;
    }

    // The panels cover the sides of the canvas: shift the view's centre to the middle of what is visible
    setFrame(frame) {
      this.frame = frame;
      this.resize();
    }

    resize() {
      const w = window.innerWidth;
      const h = window.innerHeight;
      this.renderer.setSize(w, h);
      this.labelRenderer.setSize(w, h);
      this.camera.aspect = w / h;
      const { left, right } = this.frame;
      const cx = (left + (w - right)) / 2;
      this.camera.setViewOffset(w, h, w / 2 - cx, -20, w, h);
      this.camera.updateProjectionMatrix();
      const px = (h * this.renderer.getPixelRatio()) / (2 * Math.tan((this.camera.fov * Math.PI) / 360));
      for (const G of [this.gas, this.liq, this.lift, this.inflow]) if (G) G.pts.material.uniforms.uPx.value = px;
    }

    // --- Pointer ------------------------------------------------------------------------------------------------------
    bindPointer() {
      const el = this.renderer.domElement;
      let down = null;
      el.addEventListener('pointermove', (e) => {
        this.pointerEvent = e;
      });
      el.addEventListener('pointerleave', () => {
        this.pointerEvent = null;
        this.hoverRing.visible = false;
        if (this.onHover) this.onHover(null);
      });
      el.addEventListener('pointerdown', (e) => {
        down = { x: e.clientX, y: e.clientY };
      });
      el.addEventListener('pointerup', (e) => {
        if (!down || Math.hypot(e.clientX - down.x, e.clientY - down.y) > 5) return;
        const hit = this.pick(e);
        if (hit && hit.i !== undefined && this.onPick) this.onPick(hit.i);
        else if (hit && hit.part && this.onPart) this.onPart(hit.part, e);
      });
    }

    pick(e) {
      const rect = this.renderer.domElement.getBoundingClientRect();
      this.pointer.set(((e.clientX - rect.left) / rect.width) * 2 - 1, -((e.clientY - rect.top) / rect.height) * 2 + 1);
      this.raycaster.setFromCamera(this.pointer, this.camera);
      const targets = [this.tubing];
      for (const k of ['valve', 'packer', 'perforations', 'wellhead', 'choke', 'separator', 'compressor', 'flowline']) {
        targets.push(...(this.parts[k] || []));
      }
      targets.push(...this.earth.children.filter((m) => m.userData.part));
      const hits = this.raycaster.intersectObjects(targets, false);
      if (!hits.length) return null;
      const h = hits[0];
      if (h.object === this.tubing) {
        const seg = Math.floor(h.faceIndex / (2 * this.tubRad));
        const s = ((seg + 0.5) / this.tubSeg) * this.L;
        return { i: MWT.nearestPoint(s), s, point: h.point };
      }
      return { part: h.object.userData.part, layer: h.object.userData.layer, point: h.point };
    }

    hoverStep() {
      const e = this.pointerEvent;
      if (!e) return;
      this.pointerEvent = null;
      const hit = this.pick(e);
      if (hit && hit.i !== undefined && this.root) {
        this.orient(this.hoverRing, MWT.S[hit.i], 'z');
        this.hoverRing.visible = true;
      } else this.hoverRing.visible = false;
      if (this.onHover) this.onHover(hit, e);
    }

    select(i) {
      if (i === null || i === undefined) {
        this.selRing.visible = false;
        return;
      }
      this.orient(this.selRing, MWT.S[i], 'z');
      this.selRing.visible = true;
    }

    render(dt) {
      this.stepCamera(dt);
      this.controls.update();
      this.hoverStep();
      this.updateParticles(dt);
      this.renderer.render(this.scene, this.camera);
      this.labelRenderer.render(this.scene, this.camera);
    }
  }

  MWT.WellScene = WellScene;
  MWT.R_TUB = R_TUB;
})();
