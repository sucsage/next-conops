"use client";

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { FilesetResolver, HandLandmarker } from "@mediapipe/tasks-vision";
import type { HandLandmarkerResult, NormalizedLandmark } from "@mediapipe/tasks-vision";

const WASM_BASE = "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.35/wasm";
const MODEL_URL =
  "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task";

const COLORS = [
  "#00f5c4", "#ff6b6b", "#ffd93d", "#6bcbff", "#ff9ff3",
  "#ffffff", "#a8e6cf", "#ff8b94", "#ffaaa5", "#ffd3b6",
  "#c7ceea", "#b5ead7", "#f8b500", "#845ec2", "#4fc3f7",
];

const BRUSHES = [
  { size: 3, label: "S" },
  { size: 6, label: "M" },
  { size: 12, label: "L" },
];

const HAND_CONNECTIONS: ReadonlyArray<readonly [number, number]> = [
  [0, 1], [1, 2], [2, 3], [3, 4],
  [0, 5], [5, 6], [6, 7], [7, 8],
  [0, 9], [9, 10], [10, 11], [11, 12],
  [0, 13], [13, 14], [14, 15], [15, 16],
  [0, 17], [17, 18], [18, 19], [19, 20],
  [5, 9], [9, 13], [13, 17],
];

type Point = { x: number; y: number };
type Stroke = { color: string; size: number; points: Point[] };

function countExtendedFingers(lm: NormalizedLandmark[]) {
  const pairs: ReadonlyArray<readonly [number, number]> = [
    [8, 6],
    [12, 10],
    [16, 14],
    [20, 18],
  ];
  let count = 0;
  for (const [tip, pip] of pairs) {
    if (lm[tip].y < lm[pip].y) count += 1;
  }
  return count;
}

function fmtCoord(l: NormalizedLandmark) {
  return `${l.x.toFixed(2)},${l.y.toFixed(2)}`;
}

export default function Home() {
  const videoRef = useRef<HTMLVideoElement>(null);
  const drawCanvasRef = useRef<HTMLCanvasElement>(null);
  const overlayCanvasRef = useRef<HTMLCanvasElement>(null);
  const canvasAreaRef = useRef<HTMLDivElement>(null);

  const landmarkerRef = useRef<HandLandmarker | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const rafRef = useRef<number | null>(null);
  const lastVideoTimeRef = useRef(-1);
  const lastFrameTimeRef = useRef(performance.now());

  const strokesRef = useRef<Stroke[]>([]);
  const currentStrokeRef = useRef<Stroke | null>(null);
  const totalPointsRef = useRef(0);
  const drawingModeRef = useRef(false);
  const currentColorRef = useRef(COLORS[0]);
  const currentBrushRef = useRef(BRUSHES[1].size);

  const [modelReady, setModelReady] = useState(false);
  const [modelError, setModelError] = useState<string | null>(null);
  const [cameraStarted, setCameraStarted] = useState(false);
  const [drawingMode, setDrawingMode] = useState(false);
  const [handDetected, setHandDetected] = useState(false);
  const [currentColor, setCurrentColor] = useState(COLORS[0]);
  const [currentBrush, setCurrentBrush] = useState(BRUSHES[1].size);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [stats, setStats] = useState({ fps: 0, strokes: 0, points: 0, hands: 0 });
  const [landmarks, setLandmarks] = useState<{
    lm0: string;
    lm4: string;
    lm8: string;
    lm12: string;
    gesture: string;
  }>({ lm0: "—", lm4: "—", lm8: "—", lm12: "—", gesture: "—" });

  useEffect(() => {
    currentColorRef.current = currentColor;
  }, [currentColor]);

  useEffect(() => {
    currentBrushRef.current = currentBrush;
  }, [currentBrush]);

  useEffect(() => {
    drawingModeRef.current = drawingMode;
    if (!drawingMode && currentStrokeRef.current) {
      const stroke = currentStrokeRef.current;
      if (stroke.points.length > 1) strokesRef.current.push(stroke);
      currentStrokeRef.current = null;
    }
  }, [drawingMode]);

  const showError = useCallback((msg: string) => {
    setErrorMsg(msg);
    window.setTimeout(() => setErrorMsg(null), 4000);
  }, []);

  const resizeCanvases = useCallback(() => {
    const area = canvasAreaRef.current;
    const drawCanvas = drawCanvasRef.current;
    const overlay = overlayCanvasRef.current;
    if (!area || !drawCanvas || !overlay) return;

    const w = area.clientWidth;
    const h = area.clientHeight;

    if (drawCanvas.width !== w || drawCanvas.height !== h) {
      drawCanvas.width = w;
      drawCanvas.height = h;
    }
    if (overlay.width !== w || overlay.height !== h) {
      overlay.width = w;
      overlay.height = h;
    }

    const ctx = drawCanvas.getContext("2d");
    if (!ctx) return;
    ctx.clearRect(0, 0, w, h);
    for (const stroke of strokesRef.current) {
      drawStrokeOn(ctx, stroke);
    }
  }, []);

  useEffect(() => {
    const onResize = () => resizeCanvases();
    window.addEventListener("resize", onResize);
    resizeCanvases();
    return () => window.removeEventListener("resize", onResize);
  }, [resizeCanvases]);

  const clearAll = useCallback(() => {
    strokesRef.current = [];
    currentStrokeRef.current = null;
    totalPointsRef.current = 0;
    const drawCanvas = drawCanvasRef.current;
    const ctx = drawCanvas?.getContext("2d");
    if (drawCanvas && ctx) ctx.clearRect(0, 0, drawCanvas.width, drawCanvas.height);
    setStats((s) => ({ ...s, strokes: 0, points: 0 }));
  }, []);

  const loadModel = useCallback(async () => {
    setModelError(null);
    try {
      const fileset = await FilesetResolver.forVisionTasks(WASM_BASE);
      const existing = landmarkerRef.current;
      landmarkerRef.current = await HandLandmarker.createFromOptions(fileset, {
        baseOptions: { modelAssetPath: MODEL_URL, delegate: "GPU" },
        numHands: 1,
        runningMode: "VIDEO",
        minHandDetectionConfidence: 0.7,
        minHandPresenceConfidence: 0.5,
        minTrackingConfidence: 0.6,
      });
      existing?.close();
      setModelReady(true);
    } catch (cause) {
      setModelError(cause instanceof Error ? cause.message : "Unknown model load error");
    }
  }, []);

  useEffect(() => {
    void loadModel();
  }, [loadModel]);

  const tick = useCallback(() => {
    rafRef.current = requestAnimationFrame(tick);

    const landmarker = landmarkerRef.current;
    const video = videoRef.current;
    const overlay = overlayCanvasRef.current;
    const drawCanvas = drawCanvasRef.current;
    if (
      !landmarker ||
      !video ||
      !overlay ||
      !drawCanvas ||
      video.readyState < HTMLMediaElement.HAVE_CURRENT_DATA
    ) {
      return;
    }

    if (video.currentTime === lastVideoTimeRef.current) return;
    lastVideoTimeRef.current = video.currentTime;

    const now = performance.now();
    const fps = Math.round(1000 / Math.max(1, now - lastFrameTimeRef.current));
    lastFrameTimeRef.current = now;

    let results: HandLandmarkerResult;
    try {
      results = landmarker.detectForVideo(video, now);
    } catch (cause) {
      showError(cause instanceof Error ? cause.message : "Inference failed");
      return;
    }

    const W = overlay.width;
    const H = overlay.height;
    const oCtx = overlay.getContext("2d");
    const dCtx = drawCanvas.getContext("2d");
    if (!oCtx || !dCtx) return;

    oCtx.clearRect(0, 0, W, H);

    if (!results.landmarks || results.landmarks.length === 0) {
      setHandDetected(false);
      if (currentStrokeRef.current && currentStrokeRef.current.points.length > 0) {
        strokesRef.current.push(currentStrokeRef.current);
        currentStrokeRef.current = null;
      }
      setStats({
        fps,
        strokes: strokesRef.current.length,
        points: totalPointsRef.current,
        hands: 0,
      });
      setLandmarks({ lm0: "—", lm4: "—", lm8: "—", lm12: "—", gesture: "—" });
      return;
    }

    setHandDetected(true);
    const lm = results.landmarks[0];
    const px = (l: NormalizedLandmark) => l.x * W;
    const py = (l: NormalizedLandmark) => l.y * H;

    oCtx.strokeStyle = "rgba(0,245,196,0.35)";
    oCtx.lineWidth = 1.5;
    for (const [a, b] of HAND_CONNECTIONS) {
      oCtx.beginPath();
      oCtx.moveTo(px(lm[a]), py(lm[a]));
      oCtx.lineTo(px(lm[b]), py(lm[b]));
      oCtx.stroke();
    }

    oCtx.fillStyle = "rgba(0,245,196,0.5)";
    for (const l of lm) {
      oCtx.beginPath();
      oCtx.arc(px(l), py(l), 3, 0, Math.PI * 2);
      oCtx.fill();
    }

    const keyPoints: Record<number, string> = { 0: "#888", 4: "#aaa", 8: "#ff6b6b", 12: "#ffd93d" };
    for (const [idStr, color] of Object.entries(keyPoints)) {
      const id = Number(idStr);
      const l = lm[id];
      oCtx.beginPath();
      oCtx.arc(px(l), py(l), 6, 0, Math.PI * 2);
      oCtx.fillStyle = color;
      oCtx.fill();
      oCtx.strokeStyle = "white";
      oCtx.lineWidth = 1;
      oCtx.stroke();
    }

    const fingerCount = countExtendedFingers(lm);
    let gesture = "—";

    if (fingerCount === 1) {
      gesture = "✏️ DRAW";
      if (drawingModeRef.current) {
        const x = px(lm[8]);
        const y = py(lm[8]);
        if (!currentStrokeRef.current) {
          currentStrokeRef.current = {
            color: currentColorRef.current,
            size: currentBrushRef.current,
            points: [],
          };
        }
        currentStrokeRef.current.points.push({ x, y });
        totalPointsRef.current += 1;
        drawStrokeOn(dCtx, currentStrokeRef.current);
      }
    } else if (fingerCount >= 2) {
      gesture = "✋ PAUSE";
      if (currentStrokeRef.current) {
        if (currentStrokeRef.current.points.length > 1) {
          strokesRef.current.push(currentStrokeRef.current);
        }
        currentStrokeRef.current = null;
      }
    }

    const ix = px(lm[8]);
    const iy = py(lm[8]);
    oCtx.beginPath();
    oCtx.arc(ix, iy, currentBrushRef.current / 2 + 4, 0, Math.PI * 2);
    oCtx.strokeStyle =
      drawingModeRef.current && fingerCount === 1
        ? currentColorRef.current
        : "rgba(255,255,255,0.4)";
    oCtx.lineWidth = 2;
    oCtx.stroke();

    if (drawingModeRef.current && fingerCount === 1) {
      oCtx.beginPath();
      oCtx.arc(ix, iy, 3, 0, Math.PI * 2);
      oCtx.fillStyle = currentColorRef.current;
      oCtx.fill();
    }

    setLandmarks({
      lm0: fmtCoord(lm[0]),
      lm4: fmtCoord(lm[4]),
      lm8: fmtCoord(lm[8]),
      lm12: fmtCoord(lm[12]),
      gesture,
    });
    setStats({
      fps,
      strokes: strokesRef.current.length + (currentStrokeRef.current ? 1 : 0),
      points: totalPointsRef.current,
      hands: results.landmarks.length,
    });
  }, [showError]);

  const startCamera = useCallback(async () => {
    if (!modelReady || cameraStarted) return;

    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { width: { ideal: 1280 }, height: { ideal: 720 }, facingMode: "user" },
        audio: false,
      });
      streamRef.current = stream;

      const video = videoRef.current;
      if (!video) throw new Error("Video element is not ready.");
      video.srcObject = stream;

      await new Promise<void>((resolve) => {
        if (video.readyState >= HTMLMediaElement.HAVE_METADATA) {
          resolve();
          return;
        }
        video.onloadedmetadata = () => {
          video.onloadedmetadata = null;
          resolve();
        };
      });
      await video.play();

      setCameraStarted(true);
      resizeCanvases();
      rafRef.current = requestAnimationFrame(tick);
    } catch (cause) {
      streamRef.current?.getTracks().forEach((t) => t.stop());
      streamRef.current = null;
      showError(
        "ไม่สามารถเข้าถึงกล้องได้: " + (cause instanceof Error ? cause.message : String(cause)),
      );
    }
  }, [cameraStarted, modelReady, resizeCanvases, showError, tick]);

  useEffect(() => {
    return () => {
      if (rafRef.current !== null) cancelAnimationFrame(rafRef.current);
      streamRef.current?.getTracks().forEach((t) => t.stop());
      landmarkerRef.current?.close();
    };
  }, []);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (!cameraStarted) return;
      if (e.key === "Shift") {
        e.preventDefault();
        setDrawingMode((m) => !m);
      } else if (e.code === "Space") {
        e.preventDefault();
        clearAll();
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [cameraStarted, clearAll]);

  const camLabel = cameraStarted ? "CAMERA ON" : "CAMERA OFF";
  const handLabel = handDetected ? "HAND ✓" : "NO HAND";
  const drawLabel = drawingMode ? "DRAW ON" : "DRAW OFF";

  const startBtnText = useMemo(() => {
    if (modelError) return "RELOAD";
    if (!modelReady) return "กำลังโหลดโมเดล...";
    return "เริ่มกล้อง / START CAMERA";
  }, [modelError, modelReady]);

  return (
    <div className="app">
      <header className="app-header">
        <div className="logo">
          AIR<span>/</span>CANVAS &nbsp; <span>— Hand Tracking System</span>
        </div>
        <div className="status-bar">
          <div className="status-pill">
            <div className={`status-dot ${cameraStarted ? "active" : ""}`} />
            <span>{camLabel}</span>
          </div>
          <div className="status-pill">
            <div className={`status-dot ${handDetected ? "active" : ""}`} />
            <span>{handLabel}</span>
          </div>
          <div className="status-pill">
            <div className={`status-dot ${drawingMode ? "active drawing" : ""}`} />
            <span>{drawLabel}</span>
          </div>
        </div>
      </header>

      <main className="main-grid">
        <div className="canvas-area" ref={canvasAreaRef}>
          <video ref={videoRef} autoPlay playsInline muted />
          <canvas ref={drawCanvasRef} className="draw-canvas" />
          <canvas ref={overlayCanvasRef} className="overlay-canvas" />

          {!cameraStarted ? (
            <div className="placeholder">
              <div className="placeholder-icon">✋</div>
              <div className="placeholder-text">
                HAND TRACKING / AIR CANVAS
                <br />
                กดปุ่มด้านล่างเพื่อเริ่มกล้อง
              </div>
              <button
                type="button"
                className="start-btn"
                onClick={modelError ? loadModel : startCamera}
                disabled={!modelReady && !modelError}
              >
                {startBtnText}
              </button>
              {modelError ? <div className="placeholder-text">⚠ {modelError}</div> : null}
            </div>
          ) : null}

          {drawingMode ? <div className="drawing-indicator">● DRAWING MODE ON</div> : null}
        </div>

        <aside className="sidebar">
          <div className="panel">
            <div className="panel-label">สีปากกา / Color</div>
            <div className="color-grid">
              {COLORS.map((c) => (
                <button
                  type="button"
                  key={c}
                  className={`color-swatch ${c === currentColor ? "selected" : ""}`}
                  style={{ background: c }}
                  title={c}
                  onClick={() => setCurrentColor(c)}
                />
              ))}
            </div>
          </div>

          <div className="panel">
            <div className="panel-label">ขนาดเส้น / Brush Size</div>
            <div className="brush-options">
              {BRUSHES.map((b) => {
                const d = b.size * 2 + 14;
                return (
                  <button
                    type="button"
                    key={b.label}
                    className={`brush-btn ${b.size === currentBrush ? "selected" : ""}`}
                    style={{ width: d, height: d }}
                    onClick={() => setCurrentBrush(b.size)}
                    aria-label={b.label}
                  >
                    <span
                      className="brush-dot"
                      style={{ width: b.size, height: b.size, display: "block" }}
                    />
                  </button>
                );
              })}
            </div>
          </div>

          <div className="panel">
            <div className="panel-label">ควบคุม / Controls</div>
            <div className="controls-list">
              <div className="control-item">
                <span className="key-badge">SHIFT</span>
                <span>เริ่ม/หยุดวาด</span>
              </div>
              <div className="control-item">
                <span className="key-badge">SPACEBAR</span>
                <span>ล้างหน้าจอ</span>
              </div>
              <div className="control-item">
                <span className="key-badge">☝️ 1 นิ้ว</span>
                <span>วาดเส้น</span>
              </div>
              <div className="control-item">
                <span className="key-badge">✋ 2 นิ้ว</span>
                <span>หยุดวาด</span>
              </div>
            </div>
          </div>

          <div className="panel">
            <div className="panel-label">Landmarks / จุดมือ</div>
            <div className="landmark-display">
              <div className="landmark-row">
                <span>#0 Wrist</span>
                <span className={`landmark-val ${landmarks.lm0 === "—" ? "off" : ""}`}>
                  {landmarks.lm0}
                </span>
              </div>
              <div className="landmark-row">
                <span>#8 Index Tip</span>
                <span className={`landmark-val ${landmarks.lm8 === "—" ? "off" : ""}`}>
                  {landmarks.lm8}
                </span>
              </div>
              <div className="landmark-row">
                <span>#12 Mid Tip</span>
                <span className={`landmark-val ${landmarks.lm12 === "—" ? "off" : ""}`}>
                  {landmarks.lm12}
                </span>
              </div>
              <div className="landmark-row">
                <span>#4 Thumb Tip</span>
                <span className={`landmark-val ${landmarks.lm4 === "—" ? "off" : ""}`}>
                  {landmarks.lm4}
                </span>
              </div>
              <div className="landmark-row">
                <span>Gesture</span>
                <span className={`landmark-val ${landmarks.gesture === "—" ? "off" : ""}`}>
                  {landmarks.gesture}
                </span>
              </div>
            </div>
          </div>

          <div className="panel">
            <div className="panel-label">Stats</div>
            <div className="stat-grid">
              <div className="stat-box">
                <div className="stat-num">{stats.fps}</div>
                <div className="stat-label">FPS</div>
              </div>
              <div className="stat-box">
                <div className="stat-num">{stats.strokes}</div>
                <div className="stat-label">Strokes</div>
              </div>
              <div className="stat-box">
                <div className="stat-num">{stats.points}</div>
                <div className="stat-label">Points</div>
              </div>
              <div className="stat-box">
                <div className="stat-num">{stats.hands}</div>
                <div className="stat-label">Hands</div>
              </div>
            </div>
          </div>

          <div className="panel">
            <button type="button" className="clear-btn" onClick={clearAll}>
              ⟲ Clear Canvas
            </button>
          </div>
        </aside>
      </main>

      {errorMsg ? <div className="error-toast">{errorMsg}</div> : null}
    </div>
  );
}

function drawStrokeOn(ctx: CanvasRenderingContext2D, stroke: Stroke) {
  if (stroke.points.length < 2) return;
  ctx.beginPath();
  ctx.strokeStyle = stroke.color;
  ctx.lineWidth = stroke.size;
  ctx.lineCap = "round";
  ctx.lineJoin = "round";
  ctx.moveTo(stroke.points[0].x, stroke.points[0].y);
  for (let i = 1; i < stroke.points.length; i += 1) {
    ctx.lineTo(stroke.points[i].x, stroke.points[i].y);
  }
  ctx.stroke();
}
