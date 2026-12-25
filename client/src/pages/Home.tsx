import { useEffect, useRef, useState } from "react";
import type { ChangeEvent, DragEvent, ReactNode } from "react";
import {
  ArrowDown, ArrowRight, ArrowUpRight, BatteryCharging, BrainCircuit, Camera, CameraOff,
  Check, CircuitBoard, Database, Earth, Eye, Leaf, Loader2, Lock,
  Menu, Monitor, Recycle, ScanLine, Smartphone, Sparkles, Trash2, Upload, X,
} from "lucide-react";
import { KnowledgeHubSection } from "@/components/KnowledgeHubSection";
import { PredictionResultCard } from "@/components/PredictionResultCard";
import {
  fetchAdminAnalyticsAndHistory,
  fetchRecommendations,
  predictEwasteImage,
} from "@/lib/api";
import {
  captureVideoFrameAsFile,
  getCameraErrorMessage,
  stopMediaStream,
} from "@/lib/webcam";
import type {
  AnalyticsSummary,
  CategoryDistributionItem,
  HistoryItem,
  PredictionResponse,
  RecyclingInfo,
  TrendPoint,
} from "@/lib/api";

const navigation = [
  { label: "Home", href: "#home" },
  { label: "Classification", href: "#classification" },
  { label: "Analytics", href: "#analytics" },
  { label: "Knowledge hub", href: "#knowledge" },
  { label: "About", href: "#about" },
];

const technologies = [
  { number: "01", title: "Machine learning", copy: "Models learn from the visual signatures hidden in discarded technology.", icon: BrainCircuit, tone: "mint" },
  { number: "02", title: "Computer vision", copy: "Image understanding turns an unfamiliar object into a readable signal.", icon: Eye, tone: "blue" },
  { number: "03", title: "Deep learning", copy: "Layered neural networks reveal the details that make each device distinct.", icon: CircuitBoard, tone: "lime" },
  { number: "04", title: "Intelligent classification", copy: "Recognized electronics can be organized into meaningful material streams.", icon: ScanLine, tone: "amber" },
  { number: "05", title: "Data analytics", copy: "A clearer picture of what we discard can inform smarter recovery decisions.", icon: Database, tone: "violet" },
];

function Reveal({ children, className = "", delay = 0 }: { children: ReactNode; className?: string; delay?: number }) {
  const ref = useRef<HTMLDivElement>(null);
  useEffect(() => {
    const node = ref.current;
    if (!node) return;
    if (window.matchMedia("(prefers-reduced-motion: reduce)").matches || !("IntersectionObserver" in window)) {
      node.classList.add("is-visible");
      return;
    }
    node.classList.add("reveal-observed");
    const observer = new IntersectionObserver(([entry]) => {
      if (entry.isIntersecting) {
        node.classList.add("is-visible");
        observer.unobserve(node);
      }
    }, { threshold: 0.12 });
    observer.observe(node);
    return () => observer.disconnect();
  }, []);
  return <div ref={ref} className={`reveal ${className}`} style={{ transitionDelay: `${delay}s` }}>{children}</div>;
}

function Wordmark({ light = false }: { light?: boolean }) {
  return (
    <a className={`wordmark ${light ? "wordmark-light" : ""}`} href="#home" aria-label="E-Waste Vision home">
      <span className="brand-glyph" aria-hidden="true"><Recycle size={17} strokeWidth={2.1} /><i /></span>
      <span>E-WASTE <b>VISION</b></span>
    </a>
  );
}

function GlobeFallback() {
  return (
    <div className="globe-fallback" aria-hidden="true">
      <div className="globe-shine" />
      <svg viewBox="0 0 360 360" className="globe-map" aria-hidden="true">
        <defs><clipPath id="earthClip"><circle cx="180" cy="180" r="152" /></clipPath></defs>
        <g clipPath="url(#earthClip)" fill="#72cf91" opacity=".77">
          <path d="M65 86l24-26 39 7 12 17-15 19-30 4-5 20-18 3-9-20-16-7zM128 139l22-13 24 9 14 26-13 28-7 40-19 35-18-11 3-33-14-26 6-27zM187 79l33-24 42 10 32 23-8 21-24 4-13 24-24-5-8-19-24 1-11-15zM220 154l32-12 25 13 7 28-16 18-28-4-17-18zM269 239l32-9 26 18-12 28-25 4-24-19z" />
        </g>
        <g fill="none" stroke="#b8ffd1" strokeOpacity=".28" strokeWidth="1">
          <ellipse cx="180" cy="180" rx="72" ry="152" /><ellipse cx="180" cy="180" rx="125" ry="152" />
          <ellipse cx="180" cy="180" rx="152" ry="58" /><ellipse cx="180" cy="180" rx="152" ry="112" />
        </g>
      </svg>
    </div>
  );
}

export default function Home() {
  const [menuOpen, setMenuOpen] = useState(false);
  const [imageFailed, setImageFailed] = useState(false);
  const artRef = useRef<HTMLDivElement>(null);
  const fileInputRef = useRef<HTMLInputElement>(null);
  const videoRef = useRef<HTMLVideoElement>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const inFlightRef = useRef(false);

  const [inputMode, setInputMode] = useState<"upload" | "camera">("upload");
  const [cameraActive, setCameraActive] = useState(false);
  const [autoScan, setAutoScan] = useState(false);
  const [cameraError, setCameraError] = useState<string | null>(null);

  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [isDragOver, setIsDragOver] = useState(false);
  const [isClassifying, setIsClassifying] = useState(false);
  const [classificationError, setClassificationError] = useState<string | null>(null);
  const [prediction, setPrediction] = useState<PredictionResponse | null>(null);
  const [recyclingInfo, setRecyclingInfo] = useState<RecyclingInfo | null>(null);

  const [adminOpen, setAdminOpen] = useState(false);
  const [adminKey, setAdminKey] = useState("");
  const [adminLoading, setAdminLoading] = useState(false);
  const [adminError, setAdminError] = useState<string | null>(null);
  const [adminData, setAdminData] = useState<{
    summary: AnalyticsSummary;
    distribution: CategoryDistributionItem[];
    trends: TrendPoint[];
    history: HistoryItem[];
  } | null>(null);

  useEffect(() => {
    return () => {
      if (previewUrl) URL.revokeObjectURL(previewUrl);
    };
  }, [previewUrl]);

  const stopCamera = () => {
    setAutoScan(false);
    setCameraActive(false);
    stopMediaStream(streamRef.current);
    streamRef.current = null;
    if (videoRef.current) {
      videoRef.current.srcObject = null;
    }
  };

  useEffect(() => {
    return () => {
      stopMediaStream(streamRef.current);
      streamRef.current = null;
    };
  }, []);

  const classifyFile = async (file: File) => {
    if (inFlightRef.current) return;
    inFlightRef.current = true;
    setIsClassifying(true);
    setClassificationError(null);

    try {
      const predResult = await predictEwasteImage(file);
      setPrediction(predResult);
      const recResult = await fetchRecommendations(predResult.predicted_class);
      setRecyclingInfo(recResult.category_info);
    } catch (err) {
      const msg = err instanceof Error ? err.message : "Unable to reach classification service.";
      setClassificationError(msg);
      setAutoScan(false);
    } finally {
      inFlightRef.current = false;
      setIsClassifying(false);
    }
  };

  const startCamera = async () => {
    setCameraError(null);
    setClassificationError(null);
    if (!navigator.mediaDevices?.getUserMedia) {
      setCameraError("Webcam access is not supported in this browser or context (requires HTTPS or localhost).");
      return;
    }
    try {
      let stream: MediaStream;
      try {
        stream = await navigator.mediaDevices.getUserMedia({
          video: { facingMode: "environment", width: { ideal: 640 }, height: { ideal: 480 } },
          audio: false,
        });
      } catch {
        stream = await navigator.mediaDevices.getUserMedia({ video: true, audio: false });
      }
      streamRef.current = stream;
      setCameraActive(true);
      if (videoRef.current) {
        videoRef.current.srcObject = stream;
        await videoRef.current.play().catch(() => undefined);
      }
    } catch (err) {
      stopCamera();
      setCameraError(getCameraErrorMessage(err));
    }
  };

  useEffect(() => {
    if (cameraActive && videoRef.current && streamRef.current && videoRef.current.srcObject !== streamRef.current) {
      videoRef.current.srcObject = streamRef.current;
      videoRef.current.play().catch(() => undefined);
    }
  }, [cameraActive]);

  const handleCaptureAndClassify = async () => {
    if (!videoRef.current || inFlightRef.current) return;
    const frameFile = await captureVideoFrameAsFile(videoRef.current, 256, 0.85);
    if (!frameFile) return;
    await classifyFile(frameFile);
  };

  useEffect(() => {
    if (!cameraActive || !autoScan) return;
    // 1.4 frames/sec (700ms) with inFlightRef guard to avoid overlapping requests
    const timer = window.setInterval(() => {
      void handleCaptureAndClassify();
    }, 700);
    return () => window.clearInterval(timer);
  }, [cameraActive, autoScan]);

  const handleModeSwitch = (mode: "upload" | "camera") => {
    if (mode === inputMode) return;
    if (mode === "upload") {
      stopCamera();
    }
    setCameraError(null);
    setClassificationError(null);
    setInputMode(mode);
  };

  const handleSelectedFile = async (file: File) => {
    if (previewUrl) URL.revokeObjectURL(previewUrl);
    setPreviewUrl(URL.createObjectURL(file));
    setPrediction(null);
    setRecyclingInfo(null);
    await classifyFile(file);
  };

  const handleFileChange = async (event: ChangeEvent<HTMLInputElement>) => {
    const file = event.target.files?.[0];
    if (!file) return;
    await handleSelectedFile(file);
    event.target.value = "";
  };

  const handleClearImage = () => {
    if (previewUrl) URL.revokeObjectURL(previewUrl);
    setPreviewUrl(null);
    setPrediction(null);
    setRecyclingInfo(null);
    setClassificationError(null);
  };

  const handleDrop = async (event: DragEvent<HTMLDivElement>) => {
    event.preventDefault();
    setIsDragOver(false);
    if (inputMode !== "upload") return;
    const file = event.dataTransfer.files?.[0];
    if (!file) return;
    await handleSelectedFile(file);
  };

  const handleLoadAdminAnalytics = async () => {
    if (!adminKey.trim()) {
      setAdminError("Enter your administrator API key.");
      return;
    }
    setAdminLoading(true);
    setAdminError(null);
    try {
      const res = await fetchAdminAnalyticsAndHistory(adminKey.trim());
      setAdminData({
        summary: res.summary,
        distribution: res.distribution.categories.filter(c => c.count > 0),
        trends: res.trends.daily_trends,
        history: res.history.items,
      });
    } catch (err) {
      setAdminData(null);
      setAdminError(err instanceof Error ? err.message : "Failed to load admin analytics.");
    } finally {
      setAdminLoading(false);
    }
  };

  useEffect(() => {
    const art = artRef.current;
    if (!art || window.matchMedia("(prefers-reduced-motion: reduce)").matches || !window.matchMedia("(pointer: fine)").matches) return;
    const update = (event: PointerEvent) => {
      const bounds = art.getBoundingClientRect();
      const x = (event.clientX - bounds.left) / bounds.width - 0.5;
      const y = (event.clientY - bounds.top) / bounds.height - 0.5;
      art.style.setProperty("--pointer-x", `${(x * 16).toFixed(1)}px`);
      art.style.setProperty("--pointer-y", `${(y * 16).toFixed(1)}px`);
    };
    const reset = () => {
      art.style.setProperty("--pointer-x", "0px");
      art.style.setProperty("--pointer-y", "0px");
    };
    art.addEventListener("pointermove", update);
    art.addEventListener("pointerleave", reset);
    return () => { art.removeEventListener("pointermove", update); art.removeEventListener("pointerleave", reset); };
  }, []);

  const closeMenu = () => setMenuOpen(false);

  return (
    <main>
      <section className="hero" id="home">
        <div className="hero-noise" aria-hidden="true" />
        <div className="hero-glow hero-glow-one" aria-hidden="true" />
        <div className="hero-glow hero-glow-two" aria-hidden="true" />
        <header className="site-header">
          <Wordmark light />
          <nav className={`main-nav ${menuOpen ? "nav-open" : ""}`} aria-label="Main navigation">
            {navigation.map(item => <a key={item.label} href={item.href} onClick={closeMenu}>{item.label}</a>)}
            <a className="nav-mobile-cta" href="#classification" onClick={closeMenu}>Explore <ArrowUpRight size={15} /></a>
          </nav>
          <a className="header-cta" href="#classification">Explore the system <ArrowUpRight size={15} /></a>
          <button className="menu-toggle" type="button" aria-label={menuOpen ? "Close navigation" : "Open navigation"} aria-expanded={menuOpen} onClick={() => setMenuOpen(!menuOpen)}>
            {menuOpen ? <X size={21} /> : <Menu size={21} />}
          </button>
        </header>

        <div className="hero-layout">
          <div className="hero-copy">
            <div className="eyebrow hero-eyebrow"><span className="signal-dot" /> INTELLIGENCE FOR A CIRCULAR FUTURE</div>
            <h1>See the waste.<br /><em>Reimagine</em> its future.</h1>
            <p className="hero-subtitle">Intelligent Electronic Waste<br className="desktop-break" /> Classification &amp; Recycling System</p>
            <p className="hero-description">An intelligent computer vision platform that identifies electronic waste, analyzes its categories and guides responsible recycling through machine learning.</p>
            <div className="hero-actions">
              <a className="button button-lime" href="#classification">Start Classification <ArrowRight size={17} /></a>
              <a className="button button-ghost" href="#technology"><span className="play-mark"><span /></span> Discover our technology</a>
            </div>
            <div className="hero-proof"><span className="proof-line" /><span>FROM DISCARDED <b>→</b> RECOGNIZED <b>→</b> RECOVERED</span></div>
          </div>

          <div className="hero-art" ref={artRef} aria-label="A glowing Earth surrounded by electronic devices">
            <div className="art-vignette" />
            {!imageFailed && <img className="earth-art" src="/manus-storage/public/async-images/aM67DG8SP7MoKkiRHbeCQQ/image-1.webp" alt="A luminous Earth surrounded by discarded electronics in a green atmosphere" onError={() => setImageFailed(true)} />}
            <GlobeFallback />
            <div className="orbit orbit-a" /><div className="orbit orbit-b" />
            <span className="orbit-node node-a" /><span className="orbit-node node-b" /><span className="orbit-node node-c" />
            <div className="art-label art-label-top"><span className="label-tick" /> MATERIAL SIGNAL <b>01 / 05</b></div>
            <div className="art-label art-label-bottom"><span className="label-pulse" /> CIRCULARITY IN MOTION</div>
            <div className="device-chip chip-phone"><Smartphone size={19} /><span>DEVICE<br /><b>01</b></span></div>
            <div className="device-chip chip-circuit"><CircuitBoard size={18} /><span>COMPONENT<br /><b>02</b></span></div>
            <div className="device-chip chip-battery"><BatteryCharging size={18} /><span>ENERGY<br /><b>03</b></span></div>
            <div className="art-index">FIG. 001 <span>—</span> THE SECOND LIFE</div>
          </div>
        </div>
        <div className="hero-bottom"><span>SEE THE SIGNAL INSIDE THE SURPLUS</span><a href="#problem" aria-label="Scroll to the challenge"><span className="scroll-orbit"><ArrowDown size={15} /></span><span>SCROLL TO EXPLORE</span></a><span className="hero-coordinates">12° 58′ N &nbsp; 77° 35′ E</span></div>
      </section>

      <section className="problem-section" id="problem">
        <div className="section-wrap problem-wrap">
          <Reveal className="problem-heading">
            <div className="eyebrow eyebrow-dark"><span className="eyebrow-number">01</span> THE CHALLENGE</div>
            <h2>Technology moves forward.<br /><span>What we leave behind</span><br />should, too.</h2>
          </Reveal>
          <div className="problem-body">
            <Reveal><p className="section-lead">Our devices make modern life possible. When they reach the end of it, their next chapter is harder to see.</p></Reveal>
            <Reveal delay={.08}><p className="body-copy">Electronic waste is complex: different devices contain different materials, components and recovery pathways. When useful electronics are misidentified or mishandled, valuable resources can be lost and environmental pressure grows.</p></Reveal>
            <Reveal delay={.14}><a className="text-link" href="#classification">A clearer way to identify e-waste <ArrowUpRight size={16} /></a></Reveal>
          </div>
          <div className="challenge-strip">
            <Reveal className="challenge-note"><span className="challenge-icon"><Monitor size={21} /></span><div><span className="micro-label">THE COMPLEXITY</span><h3>Many devices.<br />Many material paths.</h3><p>One-size-fits-all disposal overlooks what each device contains.</p></div><span className="note-index">01</span></Reveal>
            <div className="strip-connector" aria-hidden="true"><span /></div>
            <Reveal className="challenge-note" delay={.1}><span className="challenge-icon challenge-icon-green"><Eye size={21} /></span><div><span className="micro-label">THE OPPORTUNITY</span><h3>Better visibility.<br />Smarter decisions.</h3><p>Computer vision can help make the first step—recognition—more informed.</p></div><span className="note-index">02</span></Reveal>
            <div className="strip-connector" aria-hidden="true"><span /></div>
            <Reveal className="challenge-note" delay={.2}><span className="challenge-icon challenge-icon-lime"><Leaf size={21} /></span><div><span className="micro-label">THE INTENT</span><h3>Recover value.<br />Respect the planet.</h3><p>Responsible recycling starts with understanding what we have.</p></div><span className="note-index">03</span></Reveal>
          </div>
        </div>
      </section>

      <section className="classification-section" id="classification">
        <div className="classification-grid" aria-hidden="true" />
        <div className="section-wrap classification-wrap">
          <Reveal className="classification-intro">
            <div className="eyebrow"><span className="eyebrow-number">02</span> FROM IMAGE TO INSIGHT</div>
            <h2>A new lens<br />on <em>old devices.</em></h2>
            <p>Upload a JPEG or PNG image, or switch to your laptop webcam for live classification and category-specific recycling guidance.</p>
            <div style={{ display: "flex", gap: "0.5rem", marginBottom: "0.9rem", flexWrap: "wrap" }} role="tablist" aria-label="Classification input mode">
              <button
                type="button"
                role="tab"
                aria-selected={inputMode === "upload"}
                className={inputMode === "upload" ? "button button-lime" : "button button-ghost"}
                style={{ padding: "0.5rem 0.95rem", fontSize: "0.85rem" }}
                onClick={() => handleModeSwitch("upload")}
              >
                <Upload size={15} /> Upload Image
              </button>
              <button
                type="button"
                role="tab"
                aria-selected={inputMode === "camera"}
                className={inputMode === "camera" ? "button button-lime" : "button button-ghost"}
                style={{ padding: "0.5rem 0.95rem", fontSize: "0.85rem" }}
                onClick={() => handleModeSwitch("camera")}
              >
                <Camera size={15} /> Live Camera
              </button>
            </div>
            <input
              ref={fileInputRef}
              type="file"
              accept=".jpg,.jpeg,.png,image/jpeg,image/png"
              onChange={handleFileChange}
              style={{ display: "none" }}
              aria-label="Upload e-waste image"
            />
            {inputMode === "upload" ? (
              <div style={{ display: "flex", gap: "0.6rem", flexWrap: "wrap", alignItems: "center" }}>
                <button
                  type="button"
                  className="button button-lime"
                  onClick={() => fileInputRef.current?.click()}
                  disabled={isClassifying}
                >
                  {isClassifying ? <><Loader2 size={17} className="animate-spin" /> Classifying...</> : <><Upload size={17} /> Upload e-waste image</>}
                </button>
                {previewUrl && (
                  <button type="button" className="ewv-clear-btn" onClick={handleClearImage} disabled={isClassifying}>
                    <Trash2 size={14} /> Clear
                  </button>
                )}
              </div>
            ) : (
              <div style={{ display: "flex", gap: "0.6rem", flexWrap: "wrap", alignItems: "center" }}>
                {!cameraActive ? (
                  <button type="button" className="button button-lime" onClick={startCamera}>
                    <Camera size={17} /> Start Camera
                  </button>
                ) : (
                  <>
                    <button
                      type="button"
                      className="button button-lime"
                      onClick={handleCaptureAndClassify}
                      disabled={isClassifying}
                    >
                      {isClassifying ? <><Loader2 size={17} className="animate-spin" /> Classifying...</> : <><ScanLine size={17} /> Capture &amp; Classify</>}
                    </button>
                    <button
                      type="button"
                      className="button button-ghost"
                      onClick={() => setAutoScan((v) => !v)}
                    >
                      {autoScan ? "Pause Auto (~1.4 fps)" : "Auto Scan (~1.4 fps)"}
                    </button>
                    <button type="button" className="button button-ghost" onClick={stopCamera}>
                      <CameraOff size={16} /> Stop Camera
                    </button>
                  </>
                )}
              </div>
            )}
            {cameraError && (
              <div style={{ marginTop: "1rem", padding: "0.85rem 1rem", borderRadius: "10px", background: "rgba(239,68,68,0.14)", border: "1px solid rgba(239,68,68,0.4)", color: "#fecaca", fontSize: "0.9rem" }}>
                <strong>Camera Error:</strong> {cameraError}
              </div>
            )}
            {classificationError && (
              <div style={{ marginTop: "1rem", padding: "0.85rem 1rem", borderRadius: "10px", background: "rgba(239,68,68,0.14)", border: "1px solid rgba(239,68,68,0.4)", color: "#fecaca", fontSize: "0.9rem" }}>
                <strong>Classification Error:</strong> {classificationError}
              </div>
            )}
            {prediction && (
              <PredictionResultCard
                prediction={prediction}
                recyclingInfo={recyclingInfo}
              />
            )}
          </Reveal>
          <Reveal className="classification-visual" delay={.12}>
            <div
              className={`scan-frame ${isDragOver ? "is-drag-over" : ""}`}
              onClick={() => { if (inputMode === "upload") fileInputRef.current?.click(); }}
              onDragOver={(e) => { if (inputMode === "upload") { e.preventDefault(); setIsDragOver(true); } }}
              onDragLeave={() => setIsDragOver(false)}
              onDrop={handleDrop}
              style={{ cursor: inputMode === "upload" ? "pointer" : "default" }}
              role={inputMode === "upload" ? "button" : undefined}
              tabIndex={inputMode === "upload" ? 0 : undefined}
              onKeyDown={(e) => { if (inputMode === "upload" && (e.key === "Enter" || e.key === " ")) fileInputRef.current?.click(); }}
            >
              <div className="scan-top"><span><span className="scan-led" /> {inputMode === "camera" ? "LIVE WEBCAM" : "VISUAL INPUT"}</span><span>EWV / 001</span></div>
              <div className="scan-device">
                {inputMode === "camera" ? (
                  cameraActive ? (
                    <video
                      ref={videoRef}
                      autoPlay
                      playsInline
                      muted
                      style={{ width: "100%", height: "100%", objectFit: "cover", borderRadius: "10px" }}
                    />
                  ) : (
                    <div style={{ display: "flex", flexDirection: "column", alignItems: "center", justifyContent: "center", height: "100%", gap: "0.5rem", opacity: 0.8 }}>
                      <Camera size={36} />
                      <span style={{ fontSize: "0.82rem" }}>Click &ldquo;Start Camera&rdquo; to preview</span>
                    </div>
                  )
                ) : previewUrl ? (
                  <img src={previewUrl} alt="Uploaded e-waste preview" style={{ width: "100%", height: "100%", objectFit: "cover", borderRadius: "10px" }} />
                ) : (
                  <><div className="scan-phone"><span className="phone-camera" /><span className="phone-glint" /><span className="recognition-box"><i /><i /><i /><i /></span></div><div className="scan-crosshair" /></>
                )}
              </div>
              <div className="scan-data"><div><span className="micro-label">RECOGNITION PATH</span><strong>{prediction ? prediction.predicted_class.replaceAll("_", " ") : "Electronics"} <ArrowRight size={14} /> Next step</strong></div><span className="scan-bars"><i /><i /><i /><i /><i /><i /><i /><i /></span></div>
              <div className="scan-foot"><span><Sparkles size={13} /> {isClassifying ? "ANALYZING..." : inputMode === "camera" ? (cameraActive ? (autoScan ? "AUTO SCANNING" : "CAMERA READY") : "CAMERA IDLE") : (isDragOver ? "DROP IMAGE TO CLASSIFY" : "DROP OR CLICK TO UPLOAD")}</span><span>01 — 03</span></div>
            </div>
            <span className="visual-caption">Softmax scores are model estimates, not calibrated guarantees.</span>
          </Reveal>
        </div>
        <div className="classification-marquee" aria-hidden="true"><span>RECOGNIZE</span><i>✳</i><span>UNDERSTAND</span><i>✳</i><span>RECOVER</span><i>✳</i><span>REPEAT</span></div>
      </section>

      <section className="technology-section" id="technology">
        <div className="section-wrap technology-wrap">
          <div className="technology-top">
            <Reveal><div className="eyebrow eyebrow-dark"><span className="eyebrow-number">03</span> THE INTELLIGENCE LAYER</div><h2>Built to see<br /><span>what's possible.</span></h2></Reveal>
            <Reveal className="technology-aside"><p>Five complementary disciplines form the foundation of a more informed approach to electronic waste.</p><a className="text-link" href="#about">Our approach <ArrowUpRight size={16} /></a></Reveal>
          </div>
          <div className="technology-list">
            {technologies.map((item, i) => {
              const Icon = item.icon;
              return <Reveal key={item.number} delay={i * .055}><article className="technology-row">
                <span className="tech-number">{item.number}</span><span className={`tech-icon tone-${item.tone}`}><Icon size={22} strokeWidth={1.65} /></span><div className="tech-copy"><h3>{item.title}</h3><p>{item.copy}</p></div><span className="tech-check"><Check size={17} /></span><ArrowUpRight className="tech-arrow" size={19} />
              </article></Reveal>;
            })}
          </div>
        </div>
      </section>

      <KnowledgeHubSection />

      <section className="closing-section" id="analytics">
        <div className="closing-orbit" aria-hidden="true"><span /><span /><span /></div>
        <div className="section-wrap closing-wrap">
          <Reveal>
            <div className="eyebrow"><span className="signal-dot" /> A MORE THOUGHTFUL NEXT STEP</div>
            <h2>Every device<br />has <em>a next life.</em></h2>
            <p>Let’s make it easier to see what can be recovered—and where the journey can go from here.</p>
            <div style={{ display: "flex", gap: "0.75rem", flexWrap: "wrap" }}>
              <a className="button button-lime" href="#classification">Explore the vision <ArrowRight size={17} /></a>
              <button type="button" className="button button-ghost" onClick={() => setAdminOpen(!adminOpen)}>
                <Lock size={15} /> {adminOpen ? "Hide Admin Analytics" : "Admin Analytics"}
              </button>
            </div>
            {adminOpen && (
              <div className="ewv-admin-panel">
                <div style={{ display: "flex", gap: "0.5rem", flexWrap: "wrap" }}>
                  <input
                    type="password"
                    value={adminKey}
                    onChange={(e) => setAdminKey(e.target.value)}
                    placeholder="Enter X-Admin-API-Key"
                    style={{ flex: 1, minWidth: "200px", padding: "0.55rem 0.75rem", borderRadius: "8px", border: "1px solid rgba(255,255,255,0.22)", background: "rgba(255,255,255,0.08)", color: "#fff" }}
                  />
                  <button type="button" className="button button-lime" onClick={handleLoadAdminAnalytics} disabled={adminLoading}>
                    {adminLoading ? "Loading..." : "Load Analytics"}
                  </button>
                </div>
                {adminError && <p style={{ color: "#fecaca", marginTop: "0.65rem", fontSize: "0.85rem" }}>{adminError}</p>}
                {adminData && (
                  <div style={{ marginTop: "0.85rem", fontSize: "0.85rem", lineHeight: 1.5 }}>
                    <div className="ewv-kpi-grid">
                      <div className="ewv-kpi-card">
                        <span>Total Predictions</span>
                        <strong>{adminData.summary.total_predictions}</strong>
                      </div>
                      <div className="ewv-kpi-card">
                        <span>Top Category</span>
                        <strong>{adminData.summary.most_frequent_category?.replaceAll("_", " ") ?? "N/A"}</strong>
                      </div>
                      <div className="ewv-kpi-card">
                        <span>Avg Score</span>
                        <strong>{(adminData.summary.average_confidence * 100).toFixed(1)}%</strong>
                      </div>
                      <div className="ewv-kpi-card">
                        <span>Avg Latency</span>
                        <strong>{adminData.summary.average_inference_time_ms} ms</strong>
                      </div>
                    </div>
                    <p style={{ margin: "0.75rem 0 0.5rem 0", opacity: 0.75, fontSize: "0.78rem" }}>{adminData.summary.note}</p>
                    {adminData.history.length > 0 && (
                      <div style={{ marginTop: "0.5rem" }}>
                        <strong>Recent Predictions:</strong>
                        <ul style={{ margin: "0.35rem 0 0 1rem", padding: 0 }}>
                          {adminData.history.map((h) => (
                            <li key={h.id}>#{h.id} {h.predicted_class.replaceAll("_", " ")} ({(h.confidence * 100).toFixed(1)}%, {h.inference_time_ms} ms)</li>
                          ))}
                        </ul>
                      </div>
                    )}
                  </div>
                )}
              </div>
            )}
          </Reveal>
          <div className="closing-mark" aria-hidden="true"><Earth size={70} strokeWidth={.8} /><span><Recycle size={30} /></span></div>
        </div>
      </section>

      <footer className="site-footer" id="about">
        <div className="section-wrap footer-main"><div className="footer-brand"><Wordmark light /><p>See the waste. Understand the impact.<br />Transform the future.</p></div><div className="footer-links"><div><span className="micro-label">EXPLORE</span><a href="#home">Home</a><a href="#classification">Classification</a><a href="#analytics">Analytics</a></div><div><span className="micro-label">DISCOVER</span><a href="#knowledge">Knowledge hub</a><a href="#technology">Technology</a><a href="#problem">The challenge</a></div></div><a className="back-top" href="#home" aria-label="Back to top"><ArrowUpRight size={18} /></a></div>
        <div className="section-wrap footer-bottom"><span>© 2026 E-WASTE VISION</span><span>INTELLIGENCE FOR A CIRCULAR FUTURE</span><span>FRONTEND PROJECT · IN DEVELOPMENT</span></div>
      </footer>
    </main>
  );
}
