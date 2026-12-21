/*
  Copyright (C) 2024 Solution Seeker AS
  Licensed under the PolyForm Noncommercial License 1.0.0 (see LICENSE).
  Commercial use requires a license from Solution Seeker AS.

  A look inside the pipe at one grid point: a sketch of its flow regime, with the gas and the liquid moving at the
  solution's velocities, in slow motion. The pipe's diameter is one unit and its length five.
*/
(function () {
  'use strict';
  const MWT = window.MWT;

  const LEN = 5;
  const HALF = LEN / 2;
  const SLOWMO = 30; // The flow is shown this many times slower than real time
  const MAXB = 1400;
  const MAXD = 260;
  const NTRACE = 240;
  // The direction of the camera, in the lathe's angle (x = r sin phi, z = r cos phi) and in the tracers' angle
  // (x = r cos phi, z = r sin phi): the annular film is drawn a quarter turn from it, on either side
  const CAM = [2.6, 0.9, 8.6];
  const CUT = Math.atan2(CAM[0], CAM[2]);
  const TRACER_CUT = Math.atan2(CAM[2], CAM[0]);
  const BAND = 1.1; // The angular width of each band of the annular film (rad)

  class Microscope {
    constructor(container, THREE) {
      this.THREE = THREE;
      this.container = container;
      const w = container.clientWidth || 210;
      const h = container.clientHeight || 260;
      const r = (this.renderer = new THREE.WebGLRenderer({ antialias: true }));
      r.setPixelRatio(Math.min(window.devicePixelRatio, 2));
      r.setSize(w, h);
      r.setClearColor(0x020617);
      r.localClippingEnabled = true;
      container.appendChild(r.domElement);
      // Clip what pokes out of the pipe's ends; the planes follow the pipe's tilt (set)
      this.clip = [new THREE.Plane(new THREE.Vector3(0, -1, 0), HALF), new THREE.Plane(new THREE.Vector3(0, 1, 0), HALF)];
      const scene = (this.scene = new THREE.Scene());
      this.camera = new THREE.PerspectiveCamera(36, w / h, 0.1, 100);
      this.camera.position.set(...CAM);
      this.camera.lookAt(0, 0, 0);
      scene.add(new THREE.HemisphereLight(0xe0f2fe, 0x0f172a, 2.2));
      const key = new THREE.DirectionalLight(0xffffff, 2.4);
      key.position.set(3, 5, 6);
      scene.add(key);

      const g = (this.group = new THREE.Group());
      scene.add(g);
      const glass = new THREE.Mesh(
        new THREE.CylinderGeometry(0.5, 0.5, LEN, 48, 1, true),
        new THREE.MeshStandardMaterial({
          color: 0xcbd5e1, transparent: true, opacity: 0.16, roughness: 0.1, side: THREE.DoubleSide, depthWrite: false,
        })
      );
      glass.renderOrder = 5;
      g.add(glass);
      for (const y of [-HALF, HALF]) {
        const ring = new THREE.Mesh(
          new THREE.TorusGeometry(0.5, 0.018, 8, 48),
          new THREE.MeshBasicMaterial({ color: 0x94a3b8 })
        );
        ring.rotation.x = Math.PI / 2;
        ring.position.y = y;
        g.add(ring);
      }
      this.liquid = new THREE.Mesh(
        new THREE.CylinderGeometry(0.488, 0.488, LEN, 48, 1, false),
        new THREE.MeshStandardMaterial({ color: 0xb45309, transparent: true, opacity: 0.3, depthWrite: false })
      );
      this.liquid.renderOrder = 1;
      g.add(this.liquid);

      const bubbleMat = new THREE.MeshStandardMaterial({
        color: 0xf0f9ff, roughness: 0.12, transparent: true, opacity: 0.92, emissive: 0x0c4a6e, emissiveIntensity: 0.25,
        clippingPlanes: this.clip,
      });
      this.bubbles = new THREE.InstancedMesh(new THREE.SphereGeometry(1, 14, 10), bubbleMat, MAXB);
      this.bubbles.renderOrder = 3;
      g.add(this.bubbles);
      this.droplets = new THREE.InstancedMesh(
        new THREE.SphereGeometry(1, 8, 6),
        new THREE.MeshStandardMaterial({ color: 0xf59e0b, emissive: 0x78350f, emissiveIntensity: 0.4, clippingPlanes: this.clip }),
        MAXD
      );
      g.add(this.droplets);
      this.taylor = [];
      for (let k = 0; k < 3; k++) {
        const m = new THREE.Mesh(new THREE.SphereGeometry(1, 32, 24), bubbleMat);
        m.renderOrder = 3;
        g.add(m);
        this.taylor.push(m);
      }
      // The liquid film of annular flow, drawn as a section: two wavy bands on the walls to the left and right as seen
      // from the camera, rebuilt each frame
      this.filmProfile = 48;
      this.film = new THREE.Group();
      const filmMat = new THREE.MeshStandardMaterial({
        color: 0xd97706, transparent: true, opacity: 0.9, side: THREE.DoubleSide, roughness: 0.3, depthWrite: false,
      });
      this.filmBands = [-1, 1].map((side) => {
        const m = new THREE.Mesh(this.filmGeometry(0.45, 0, side), filmMat);
        m.userData.side = side;
        this.film.add(m);
        return m;
      });
      g.add(this.film);
      // The gas core of annular flow, pale, in front of the film's far side
      this.core = new THREE.Mesh(
        new THREE.CylinderGeometry(1, 1, LEN, 40, 1, true),
        new THREE.MeshStandardMaterial({
          color: 0xf8fafc, transparent: true, opacity: 0.3, side: THREE.DoubleSide, roughness: 0.6, depthWrite: false,
        })
      );
      this.core.renderOrder = 1;
      g.add(this.core);
      // Liquid tracers
      const tg = new THREE.BufferGeometry();
      tg.setAttribute('position', new THREE.BufferAttribute(new Float32Array(3 * NTRACE), 3));
      this.tracers = new THREE.Points(
        tg,
        new THREE.PointsMaterial({ color: 0x451a03, size: 0.055, sizeAttenuation: true, transparent: true, opacity: 0.9 })
      );
      this.tracers.renderOrder = 2;
      g.add(this.tracers);
      this.tr = { y: new Float32Array(NTRACE), r: new Float32Array(NTRACE), phi: new Float32Array(NTRACE) };
      this.b = { y: new Float32Array(MAXB), r: new Float32Array(MAXB), phi: new Float32Array(MAXB), s: new Float32Array(MAXB), w: new Float32Array(MAXB) };
      this.d = { y: new Float32Array(MAXD), r: new Float32Array(MAXD), phi: new Float32Array(MAXD), s: new Float32Array(MAXD) };
      this.time = 0;
      this.mat4 = new THREE.Matrix4();
      this.quat = new THREE.Quaternion();
      this.vec = new THREE.Vector3();
      this.scl = new THREE.Vector3();
      this.state = null;
    }

    // One band of the film: a sector of the ring, centred a quarter turn from the camera's direction
    filmGeometry(rCore, t, side) {
      const mid = CUT + (side * Math.PI) / 2;
      return new this.THREE.LatheGeometry(this.filmPoints(rCore, t), 12, mid - BAND / 2, BAND);
    }

    filmPoints(rCore, t) {
      const V = this.THREE.Vector2;
      const pts = [];
      const n = this.filmProfile;
      for (let k = 0; k <= n; k++) {
        const y = -HALF + (k / n) * LEN;
        const wave = 0.022 * Math.sin(7 * y - 9 * t) + 0.012 * Math.sin(17 * y - 14 * t + 1.3);
        pts.push(new V(Math.max(0.3, rCore + wave), y));
      }
      for (let k = n; k >= 0; k--) pts.push(new V(0.488, -HALF + (k / n) * LEN));
      pts.push(pts[0].clone());
      return pts;
    }

    // Configure for grid point i of a root
    set(root, i) {
      const regime = MWT.D.regimes[root.regime[i]];
      const alpha = root.alpha[i];
      const cos = MWT.cosAt(i);
      const scale = 1 / MWT.W.D / SLOWMO; // m/s to units per second on screen
      this.state = { regime, alpha, vg: root.vg[i] * scale, vl: root.vl[i] * scale };
      const theta = Math.acos(Math.min(1, cos));
      this.group.rotation.z = -theta;
      const up = new this.THREE.Vector3(Math.sin(theta), Math.cos(theta), 0);
      this.clip[0].normal.copy(up).negate();
      this.clip[1].normal.copy(up);
      const Vp = Math.PI * 0.25 * LEN;
      let nb = 0;
      let rb = 0.07;
      this.liquid.visible = regime !== 'annular';
      this.film.visible = regime === 'annular';
      this.core.visible = regime === 'annular';
      for (const t of this.taylor) t.visible = false;
      this.droplets.count = 0;
      if (regime === 'bubbly' || regime === 'dispersed-bubbly') {
        rb = regime === 'bubbly' ? 0.075 : 0.035;
        nb = Math.round((alpha * Vp) / ((4 / 3) * Math.PI * rb ** 3));
        if (nb > MAXB) {
          rb = Math.cbrt((alpha * Vp) / (MAXB * (4 / 3) * Math.PI));
          nb = MAXB;
        }
      } else if (regime === 'slug' || regime === 'churn') {
        const U = 2.5;
        const R = 0.4;
        const capsV = (4 / 3) * R ** 3;
        let ell = (alpha * 0.85 * 0.25 * U - capsV) / (R * R);
        ell = Math.min(U - 0.9, Math.max(0.15, ell));
        this.state.unit = U;
        this.state.ell = ell;
        this.taylor.forEach((t, k) => {
          t.visible = true;
          t.userData.y0 = -HALF + k * U;
          t.userData.len = ell + 2 * R;
        });
        nb = regime === 'churn' ? 160 : 70;
        rb = regime === 'churn' ? 0.06 : 0.05;
      } else if (regime === 'annular') {
        this.state.rCore = 0.5 * Math.sqrt(alpha);
        this.core.scale.set(this.state.rCore - 0.02, 1, this.state.rCore - 0.02);
        this.droplets.count = MAXD;
        for (let k = 0; k < MAXD; k++) {
          this.d.y[k] = -HALF + Math.random() * LEN;
          this.d.r[k] = Math.sqrt(Math.random()) * this.state.rCore * 0.85;
          this.d.phi[k] = Math.random() * 2 * Math.PI;
          this.d.s[k] = 0.012 + Math.random() * 0.02;
        }
      }
      this.bubbles.count = nb;
      for (let k = 0; k < nb; k++) {
        this.b.y[k] = -HALF + Math.random() * LEN;
        this.b.s[k] = rb * (0.7 + 0.6 * Math.random());
        this.b.r[k] = Math.sqrt(Math.random()) * (0.5 - this.b.s[k] - 0.01);
        this.b.phi[k] = Math.random() * 2 * Math.PI;
        this.b.w[k] = Math.random() * 6.28;
      }
      const rMax = regime === 'annular' ? 0.488 : 0.47;
      const rMin = regime === 'annular' ? this.state.rCore + 0.01 : 0;
      for (let k = 0; k < NTRACE; k++) {
        this.tr.y[k] = -HALF + Math.random() * LEN;
        this.tr.r[k] = rMin + Math.sqrt(Math.random()) * (rMax - rMin);
        // In annular flow the tracers move in the film's two bands
        this.tr.phi[k] = regime === 'annular'
          ? TRACER_CUT + (Math.random() < 0.5 ? -1 : 1) * (Math.PI / 2) + (Math.random() - 0.5) * BAND
          : Math.random() * 2 * Math.PI;
      }
    }

    render(dt) {
      const st = this.state;
      if (!st) return;
      this.time += dt;
      const t = this.time;
      const wrap = (y) => (y > HALF ? y - LEN : y);
      const M = this.mat4;
      const Q = this.quat;
      const P = this.vec;
      const S = this.scl;
      // Small bubbles
      for (let k = 0; k < this.bubbles.count; k++) {
        this.b.y[k] = wrap(this.b.y[k] + st.vg * dt);
        let r = this.b.r[k];
        const wob = st.regime === 'churn' ? 0.05 : 0.015;
        const phi = this.b.phi[k] + wob * Math.sin(3 * t + this.b.w[k]);
        // In slug and churn flow the small bubbles ride in the liquid between the Taylor bubbles, or by the wall
        if (st.unit) {
          for (const tb of this.taylor) {
            const yc = tb.position.y;
            if (Math.abs(this.b.y[k] - yc) < tb.userData.len / 2 && r < 0.43) r = 0.44;
          }
        }
        P.set(r * Math.cos(phi), this.b.y[k], r * Math.sin(phi));
        const s = this.b.s[k] * (st.regime === 'churn' ? 1 + 0.25 * Math.sin(5 * t + this.b.w[k]) : 1);
        S.set(s, s * 0.85, s);
        M.compose(P, Q.identity(), S);
        this.bubbles.setMatrixAt(k, M);
      }
      this.bubbles.instanceMatrix.needsUpdate = true;
      // Taylor bubbles
      if (st.unit) {
        const U = st.unit;
        this.taylor.forEach((tb, k) => {
          tb.userData.y0 += st.vg * dt;
          if (tb.userData.y0 > HALF + U / 2) tb.userData.y0 -= 3 * U;
          const len = tb.userData.len;
          let sx = 0.4;
          let off = 0;
          if (st.regime === 'churn') {
            sx = 0.4 * (0.85 + 0.15 * Math.sin(6 * t + k * 2));
            off = 0.05 * Math.sin(4 * t + k);
          }
          tb.position.set(off, tb.userData.y0, 0);
          tb.scale.set(sx, len / 2, sx);
          tb.rotation.z = st.regime === 'churn' ? 0.12 * Math.sin(3 * t + k) : 0;
        });
      }
      // Annular: film and droplets
      if (st.regime === 'annular') {
        for (const m of this.filmBands) {
          const geom = this.filmGeometry(st.rCore, t, m.userData.side);
          m.geometry.dispose();
          m.geometry = geom;
        }
        for (let k = 0; k < MAXD; k++) {
          this.d.y[k] = wrap(this.d.y[k] + st.vg * 1.1 * dt);
          P.set(this.d.r[k] * Math.cos(this.d.phi[k]), this.d.y[k], this.d.r[k] * Math.sin(this.d.phi[k]));
          const s = this.d.s[k];
          S.set(s, s * 1.6, s);
          M.compose(P, Q.identity(), S);
          this.droplets.setMatrixAt(k, M);
        }
        this.droplets.instanceMatrix.needsUpdate = true;
      }
      // Liquid tracers, slower near the wall
      const pos = this.tracers.geometry.attributes.position.array;
      for (let k = 0; k < NTRACE; k++) {
        const prof = st.regime === 'annular' ? 0.7 + 0.6 * ((0.5 - this.tr.r[k]) / 0.06) : 1.15 - 0.6 * (this.tr.r[k] / 0.5) ** 2;
        this.tr.y[k] = wrap(this.tr.y[k] + st.vl * Math.max(0.3, prof) * dt);
        pos[3 * k] = this.tr.r[k] * Math.cos(this.tr.phi[k]);
        pos[3 * k + 1] = this.tr.y[k];
        pos[3 * k + 2] = this.tr.r[k] * Math.sin(this.tr.phi[k]);
      }
      this.tracers.geometry.attributes.position.needsUpdate = true;
      this.renderer.render(this.scene, this.camera);
    }
  }

  MWT.Microscope = Microscope;
  MWT.SLOWMO = SLOWMO;
})();
