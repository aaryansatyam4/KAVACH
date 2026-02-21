import React, { useEffect, useMemo, useRef, useState } from "react";
import {
  Activity,
  Cpu,
  User,
  UploadCloud,
  FileCode,
  CheckCircle,
  Layers,
  Box,
  Zap,
  Dna,
  Microscope,
  Terminal,
  Database,
  Search,
  X,
  Table as TableIcon,
  ChevronRight,
  Filter,
} from "lucide-react";
import confetti from "canvas-confetti";
import clsx from "clsx";
import { twMerge } from "tailwind-merge";

import { api, type GenerateResponse } from "./api";

function cn(...inputs: (string | undefined | null | false)[]) {
  return twMerge(clsx(inputs));
}

// Optional UI placeholder table
const VINA_RESULTS = [
  { id: "C1", score: -7.6, volume: 1706, center: "15, 22, 7", size: "20, 20, 20", active: true },
  { id: "C3", score: -6.2, volume: 91, center: "16, 40, 23", size: "20, 20, 20", active: false },
  { id: "C5", score: -6.1, volume: 61, center: "10, 8, -3", size: "20, 20, 20", active: false },
  { id: "C2", score: -5.6, volume: 114, center: "5, 39, 21", size: "20, 20, 20", active: false },
  { id: "C4", score: -5.5, volume: 64, center: "19, 19, -19", size: "20, 20, 20", active: false },
];

declare global {
  interface Window {
    $3Dmol?: any;
  }
}

type VisualMode = "cartoon" | "surface" | "vdw";
type TargetingMode = "upload" | "library";

// If you keep proteins and pockets together in one folder,
// we infer based on filename patterns.
// RECOMMENDED: Keep proteins like `1hsg.pdb`, pockets like `1hsg_pocket_1.pdb`.
type TargetKind = "protein" | "pocket" | "other";

function inferKind(name: string): TargetKind {
  const n = name.toLowerCase();
  if (n.includes("pocket")) return "pocket";
  if (/^[a-z0-9]{3,6}\.pdb$/i.test(name)) return "protein";
  return "other";
}

export default function App() {
  const [visualMode, setVisualMode] = useState<VisualMode>("cartoon");
  const [targetingMode, setTargetingMode] = useState<TargetingMode>("library");

  const [isSynthesizing, setIsSynthesizing] = useState(false);
  const [logs, setLogs] = useState<string[]>([]);
  const [showToast, setShowToast] = useState(false);
  const [showResultsModal, setShowResultsModal] = useState(false);

  // Upload
  const [targetFile, setTargetFile] = useState<File | null>(null);
  const [isDragging, setIsDragging] = useState(false);

  // Library
  const [targets, setTargets] = useState<string[]>([]);
  const [selectedTarget, setSelectedTarget] = useState<string | null>(null);
  const [searchQuery, setSearchQuery] = useState("");
  const [libraryFilter, setLibraryFilter] = useState<"protein" | "pocket" | "all">("protein");

  // Results
  const [lastResult, setLastResult] = useState<GenerateResponse | null>(null);

  // Viewer
  const viewerRef = useRef<HTMLDivElement>(null);
  const glViewer = useRef<any>(null);
  const isViewerLoading = useRef(false);

  // -----------------------------
  // Init 3Dmol
  // -----------------------------
  useEffect(() => {
    if (!viewerRef.current) return;

    const $3Dmol = window.$3Dmol;
    if (!$3Dmol) {
      setLogs((p) => [...p, "ERROR: 3Dmol.js not loaded. Add script tag in index.html"]);
      return;
    }

    const viewer = $3Dmol.createViewer(viewerRef.current, {
      backgroundColor: "#0f172a",
    });
    glViewer.current = viewer;
    viewer.render();
  }, []);

  // -----------------------------
  // Load targets list
  // -----------------------------
  useEffect(() => {
    (async () => {
      try {
        const res = await api.listTargets();
        const list = (res.targets || []).map((x) => x.toLowerCase());
        setTargets(list);

        // Prefer a protein file first
        const preferred =
          list.find((t) => inferKind(t) === "protein") ||
          list.find((t) => inferKind(t) === "pocket") ||
          list[0] ||
          null;

        if (!selectedTarget && preferred) setSelectedTarget(preferred);
      } catch (e) {
        console.error(e);
        setLogs((p) => [...p, "ERROR: Could not load targets from backend (/list-targets)."]);
      }
    })();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  // -----------------------------
  // Filtered targets for UI
  // -----------------------------
  const filteredTargets = useMemo(() => {
    const q = searchQuery.trim().toLowerCase();
    return (targets || [])
      .map((name) => ({ name, kind: inferKind(name) }))
      .filter((t) => (libraryFilter === "all" ? true : t.kind === libraryFilter))
      .filter((t) => (q ? t.name.includes(q) : true))
      .sort((a, b) => {
        const order = { protein: 0, pocket: 1, other: 2 } as const;
        return order[a.kind] - order[b.kind] || a.name.localeCompare(b.name);
      });
  }, [targets, searchQuery, libraryFilter]);

  // If selected target disappears after filters, pick first
  useEffect(() => {
    if (targetingMode !== "library") return;
    if (!filteredTargets.length) return;

    if (!selectedTarget || !filteredTargets.some((x) => x.name === selectedTarget)) {
      setSelectedTarget(filteredTargets[0].name);
    }
  }, [filteredTargets, selectedTarget, targetingMode]);

  // -----------------------------
  // Style helpers (safe)
  // -----------------------------
  const applyStyles = (viewer: any, proteinModel: any, ligandModel: any | null) => {
    if (!viewer || !proteinModel) return;

    viewer.removeAllSurfaces();
    viewer.removeAllShapes();

    // Clear styles safely on the model itself
    proteinModel.setStyle({}, {});

    if (visualMode === "surface") {
      viewer.addSurface("VDW", { opacity: 0.4, color: "white" }, { model: proteinModel });
      proteinModel.setStyle({}, { cartoon: { color: "spectrum", opacity: 0.5 } });
    } else if (visualMode === "vdw") {
      proteinModel.setStyle({}, { sphere: {} });
    } else {
      proteinModel.setStyle({}, { cartoon: { color: "spectrum" } });
    }

    if (ligandModel) {

      ligandModel.setStyle({}, {});
      ligandModel.setStyle({}, {
        stick: { colorscheme: "cyanCarbon", radius: 0.2 },
        sphere: { radius: 0.5, color: "#06b6d4" },
      });
    }
  };

  const loadViewerModels = async (targetUrl: string, ligandUrl?: string) => {
    const viewer = glViewer.current;
    if (!viewer) return;

    isViewerLoading.current = true;
    try {
      viewer.removeAllSurfaces();
      viewer.removeAllShapes();
      viewer.removeAllModels();

      const proteinRes = await fetch(targetUrl);
      if (!proteinRes.ok) throw new Error(`Target fetch failed: ${proteinRes.status} ${proteinRes.statusText}`);
      const proteinData = await proteinRes.text();
      const proteinModel = viewer.addModel(proteinData, "pdb");

      let ligandModel: any = null;
      if (ligandUrl) {
        const drugRes = await fetch(ligandUrl);
        if (!drugRes.ok) throw new Error(`Ligand fetch failed: ${drugRes.status} ${drugRes.statusText}`);
        const drugData = await drugRes.text();
        ligandModel = viewer.addModel(drugData, "pdb");
      }

      applyStyles(viewer, proteinModel, ligandModel);

      // ✅ IMPORTANT: do zoom AFTER models exist, and do NOT override it later
      if (ligandModel) {
        viewer.zoomTo({ model: 1 }); // ligand focus
      } else {
        viewer.zoomTo({ model: 0 }); // protein focus
      }

      viewer.render();
    } finally {
      isViewerLoading.current = false;
    }
  };

  // Load target when selection changes in library mode
  useEffect(() => {
    if (targetingMode !== "library") return;
    if (!selectedTarget) return;

    loadViewerModels(`${api.baseUrl}/targets/${selectedTarget}`).catch((err) => {
      console.error(err);
      setLogs((p) => [...p, "ERROR: Target structure load failed."]);
    });
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [selectedTarget, targetingMode]);

  // Update visuals when visual mode changes
  useEffect(() => {
    const viewer = glViewer.current;
    if (!viewer) return;
    if (isViewerLoading.current) return;

    const proteinModel = viewer.getModel(0);
    const ligandModel = viewer.getModel(1) || null;
    if (!proteinModel) return;

    applyStyles(viewer, proteinModel, ligandModel);
    viewer.render();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [visualMode]);

  // -----------------------------
  // Confetti
  // -----------------------------
  const triggerConfetti = () => {
    const end = Date.now() + 2500;
    (function frame() {
      confetti({
        particleCount: 6,
        angle: 60,
        spread: 55,
        origin: { x: 0 },
        colors: ["#6366f1", "#06b6d4", "#ffffff"],
        shapes: ["square"],
      });
      confetti({
        particleCount: 6,
        angle: 120,
        spread: 55,
        origin: { x: 1 },
        colors: ["#6366f1", "#06b6d4", "#ffffff"],
        shapes: ["square"],
      });
      if (Date.now() < end) requestAnimationFrame(frame);
    })();
  };

  // -----------------------------
  // Synthesize
  // -----------------------------
  const handleSynthesize = async () => {
    if (isSynthesizing) return;
    setIsSynthesizing(true);
    setLogs([]);
    setLastResult(null);

    try {
      setLogs((p) => [...p, "[0.0s] Starting synthesis pipeline..."]);

      if (targetingMode === "library") {
        if (!selectedTarget) throw new Error("No target selected.");

        setLogs((p) => [...p, `[0.3s] Target selected: ${selectedTarget}`]);
        const res = await api.generate(selectedTarget);
        setLastResult(res);

        const tUrl = res.target_url.startsWith("http") ? res.target_url : `${api.baseUrl}${res.target_url}`;
        const lUrl = res.pdb_url.startsWith("http") ? res.pdb_url : `${api.baseUrl}${res.pdb_url}`;

        setLogs((p) => [...p, "[1.0s] Loading generated antidote into viewer..."]);
        await loadViewerModels(tUrl, lUrl);

        if (res.inference_logs?.stdout) setLogs((p) => [...p, "— inference stdout —", res.inference_logs.stdout]);
        if (res.inference_logs?.stderr) setLogs((p) => [...p, "— inference stderr —", res.inference_logs.stderr]);
        if (res.validation_logs?.stdout) setLogs((p) => [...p, "— validate stdout —", res.validation_logs.stdout]);
        if (res.validation_logs?.stderr) setLogs((p) => [...p, "— validate stderr —", res.validation_logs.stderr]);
      } else {
        if (!targetFile) throw new Error("No file uploaded.");

        setLogs((p) => [...p, "[0.3s] Uploading PDB..."]);
        const up = await api.uploadTarget(targetFile);
        setLogs((p) => [...p, `[0.7s] Upload success → saved as: ${up.saved_as}`]);

        // refresh targets
        try {
          const list = await api.listTargets();
          setTargets((list.targets || []).map((x) => x.toLowerCase()));
        } catch { }

        setLogs((p) => [...p, "[1.1s] Running inference + validation..."]);
        const res = await api.generate(up.saved_as);
        setLastResult(res);

        const tUrl = res.target_url.startsWith("http") ? res.target_url : `${api.baseUrl}${res.target_url}`;
        const lUrl = res.pdb_url.startsWith("http") ? res.pdb_url : `${api.baseUrl}${res.pdb_url}`;

        setLogs((p) => [...p, "[1.6s] Loading output into viewer..."]);
        await loadViewerModels(tUrl, lUrl);

        if (res.inference_logs?.stdout) setLogs((p) => [...p, "— inference stdout —", res.inference_logs.stdout]);
        if (res.inference_logs?.stderr) setLogs((p) => [...p, "— inference stderr —", res.inference_logs.stderr]);
        if (res.validation_logs?.stdout) setLogs((p) => [...p, "— validate stdout —", res.validation_logs.stdout]);
        if (res.validation_logs?.stderr) setLogs((p) => [...p, "— validate stderr —", res.validation_logs.stderr]);
      }

      setShowToast(true);
      triggerConfetti();
      setTimeout(() => setShowToast(false), 2500);
    } catch (e: any) {
      console.error(e);
      const detail = e?.detail ?? e;
      const msg =
        detail?.detail?.message ||
        detail?.message ||
        (typeof detail === "string" ? detail : JSON.stringify(detail));
      setLogs((p) => [...p, `ERROR: ${msg}`]);
    } finally {
      setIsSynthesizing(false);
    }
  };

  // Drag drop
  const onDrop = (e: React.DragEvent) => {
    e.preventDefault();
    setIsDragging(false);
    if (e.dataTransfer.files && e.dataTransfer.files[0]) setTargetFile(e.dataTransfer.files[0]);
  };

  const canSynthesize =
    !isSynthesizing &&
    ((targetingMode === "library" && !!selectedTarget) || (targetingMode === "upload" && !!targetFile));

  // -----------------------------
  // UI
  // -----------------------------
  return (
    <div className="flex flex-col h-screen bg-[var(--color-deep-space)] text-slate-300 font-sans selection:bg-indigo-500/30 overflow-hidden">
      {/* Header */}
      <header className="h-14 shrink-0 border-b border-[var(--color-card-border)] bg-[var(--color-card-bg)]/80 backdrop-blur-md flex items-center justify-between px-6 z-50">
        <div className="flex items-center gap-4">
          <div className="flex items-center gap-2 text-indigo-400">
            <Dna className="w-6 h-6 animate-pulse" />
            <span className="font-bold text-lg tracking-wider text-white">
              VIROSHIELD <span className="text-xs font-mono text-cyan-400 align-top">ALPHA</span>
            </span>
          </div>
          <div className="h-4 w-[1px] bg-slate-700 mx-2" />
          <div className="flex items-center gap-2 text-xs font-mono text-emerald-400">
            <Activity className="w-3 h-3" />
            <span>SYSTEM: NOMINAL</span>
          </div>
          <div className="flex items-center gap-2 text-xs font-mono text-cyan-400">
            <Cpu className="w-3 h-3" />
            <span>GPU CLUSTERS: ACTIVE</span>
          </div>
        </div>

        <div className="flex items-center gap-4">
          <div className="flex items-center gap-2 px-3 py-1.5 rounded-full bg-slate-800/50 border border-slate-700/50">
            <User className="w-3 h-3 text-slate-400" />
            <span className="text-xs font-mono text-slate-200">Researcher_01</span>
          </div>
        </div>
      </header>

      {/* Main grid (IMPORTANT: min-h-0 to allow inner scrolling) */}
      <main className="flex-1 min-h-0 grid grid-cols-12 gap-4 p-4 overflow-hidden">
        {/* Left */}
        <div className="col-span-3 min-h-0 flex flex-col">
          <div className="bg-[var(--color-card-bg)] border border-[var(--color-card-border)] rounded-xl p-4 flex flex-col h-full min-h-0 shadow-lg relative overflow-hidden">
            <div className="absolute top-0 left-0 w-full h-1 bg-gradient-to-r from-indigo-500 to-cyan-500 opacity-50" />

            <div className="flex items-center justify-between mb-4 shrink-0">
              <h2 className="text-sm font-semibold text-slate-100 flex items-center gap-2">
                <Layers className="w-4 h-4 text-indigo-400" />
                TARGETING MODULE
              </h2>
            </div>

            {/* Upload / Library toggle */}
            <div className="flex p-1 bg-slate-900/50 rounded-lg mb-4 border border-slate-800 shrink-0">
              <button
                onClick={() => setTargetingMode("upload")}
                className={cn(
                  "flex-1 py-1.5 text-xs font-medium rounded-md transition-all flex items-center justify-center gap-2",
                  targetingMode === "upload" ? "bg-indigo-600 text-white shadow-sm" : "text-slate-400 hover:text-slate-200"
                )}
              >
                <UploadCloud className="w-3 h-3" />
                Upload
              </button>
              <button
                onClick={() => setTargetingMode("library")}
                className={cn(
                  "flex-1 py-1.5 text-xs font-medium rounded-md transition-all flex items-center justify-center gap-2",
                  targetingMode === "library" ? "bg-cyan-600 text-white shadow-sm" : "text-slate-400 hover:text-slate-200"
                )}
              >
                <Database className="w-3 h-3" />
                Library
              </button>
            </div>

            {targetingMode === "upload" ? (
              <div
                className={cn(
                  "flex-1 min-h-0 border-2 border-dashed rounded-lg flex flex-col items-center justify-center p-6 transition-all duration-300",
                  isDragging ? "border-cyan-500 bg-cyan-500/10" : "border-slate-700 bg-slate-800/20",
                  targetFile ? "border-emerald-500/50 bg-emerald-500/5" : ""
                )}
                onDragOver={(e) => {
                  e.preventDefault();
                  setIsDragging(true);
                }}
                onDragLeave={() => setIsDragging(false)}
                onDrop={onDrop}
              >
                {targetFile ? (
                  <div className="text-center animate-in fade-in zoom-in duration-300">
                    <FileCode className="w-12 h-12 text-emerald-400 mx-auto mb-3" />
                    <p className="text-sm font-medium text-emerald-300 break-all">{targetFile.name}</p>
                    <p className="text-xs text-emerald-500/70 mt-1">Ready to upload + generate</p>
                  </div>
                ) : (
                  <div className="text-center">
                    <UploadCloud className={cn("w-12 h-12 mx-auto mb-3", isDragging ? "text-cyan-400" : "text-slate-500")} />
                    <p className="text-sm font-medium text-slate-300">Upload Protein PDB</p>
                    <p className="text-xs text-slate-500 mt-1 px-4">
                      Drop a <span className="font-mono">.pdb</span> file here.
                    </p>
                  </div>
                )}
              </div>
            ) : (
              <div className="flex-1 min-h-0 flex flex-col">
                {/* Search + filter */}
                <div className="flex items-center gap-2 mb-3 shrink-0">
                  <div className="relative flex-1">
                    <Search className="w-4 h-4 absolute left-3 top-1/2 -translate-y-1/2 text-slate-500" />
                    <input
                      type="text"
                      placeholder="Search targets..."
                      value={searchQuery}
                      onChange={(e) => setSearchQuery(e.target.value)}
                      className="w-full bg-slate-900/50 border border-slate-700 rounded-lg py-2 pl-9 pr-3 text-xs text-slate-300 focus:outline-none focus:border-cyan-500 transition-colors"
                    />
                  </div>

                  <div className="relative">
                    <div className="flex items-center gap-2 px-2 py-2 rounded-lg bg-slate-900/50 border border-slate-700">
                      <Filter className="w-4 h-4 text-slate-400" />
                      <select
                        value={libraryFilter}
                        onChange={(e) => setLibraryFilter(e.target.value as any)}
                        className="bg-transparent text-xs text-slate-200 outline-none"
                      >
                        <option value="protein">Protein</option>
                        <option value="pocket">Pocket</option>
                        <option value="all">All</option>
                      </select>
                    </div>
                  </div>
                </div>

                {/* Scroll list */}
                <div className="flex-1 min-h-0 overflow-y-auto pr-1 space-y-1">
                  {filteredTargets.length === 0 ? (
                    <div className="text-xs text-slate-500 p-3 border border-slate-800 rounded-lg bg-slate-900/30">
                      No targets found. Put files in <span className="font-mono">processed_pockets/</span>.
                    </div>
                  ) : (
                    filteredTargets.map((item) => (
                      <button
                        key={item.name}
                        onClick={() => setSelectedTarget(item.name)}
                        className={cn(
                          "w-full text-left px-3 py-2.5 rounded-lg text-xs border transition-all flex items-center justify-between",
                          selectedTarget === item.name
                            ? "bg-cyan-500/10 border-cyan-500/50 text-cyan-300"
                            : "bg-slate-800/30 border-transparent hover:bg-slate-800 hover:border-slate-700 text-slate-400"
                        )}
                      >
                        <div className="min-w-0">
                          <div className="font-medium text-slate-200 truncate">
                            {item.name.replace(".pdb", "").toUpperCase()}
                          </div>
                          <div className="text-[10px] opacity-70 truncate flex items-center gap-2">
                            <span className="truncate">{item.name}</span>
                            <span className="px-1.5 py-0.5 rounded bg-slate-900/60 border border-slate-700/60 shrink-0">
                              {item.kind.toUpperCase()}
                            </span>
                          </div>
                        </div>
                        {selectedTarget === item.name && <CheckCircle className="w-3 h-3 text-cyan-400 shrink-0" />}
                      </button>
                    ))
                  )}
                </div>
              </div>
            )}
          </div>
        </div>

        {/* Center */}
        <div className="col-span-6 min-h-0 flex flex-col">
          <div className="relative flex-1 min-h-0">
            {/* Toolbar */}
            <div className="absolute top-4 left-1/2 -translate-x-1/2 z-10 flex items-center gap-1 bg-slate-900/80 backdrop-blur-md rounded-full p-1 border border-slate-700/50 shadow-xl">
              {(["cartoon", "surface", "vdw"] as const).map((mode) => (
                <button
                  key={mode}
                  onClick={() => setVisualMode(mode)}
                  className={cn(
                    "px-4 py-1.5 rounded-full text-xs font-medium transition-all",
                    visualMode === mode
                      ? "bg-indigo-600 text-white shadow-[0_0_10px_-2px_rgba(99,102,241,0.5)]"
                      : "text-slate-400 hover:text-slate-200 hover:bg-slate-800"
                  )}
                >
                  {mode.charAt(0).toUpperCase() + mode.slice(1)}
                </button>
              ))}
            </div>

            {/* Viewer */}
            <div className="absolute inset-0 bg-black/40 rounded-2xl border border-[var(--color-card-border)] overflow-hidden shadow-2xl">
              <div ref={viewerRef} className="w-full h-full" />

              {isSynthesizing && (
                <div className="absolute inset-0 pointer-events-none z-20">
                  <div className="w-full h-[2px] bg-cyan-400 shadow-[0_0_20px_2px_rgba(6,182,212,0.8)] absolute top-0 animate-[scan_2s_linear_infinite]" />
                </div>
              )}

              <div className="absolute inset-0 pointer-events-none bg-[linear-gradient(rgba(255,255,255,0.03)_1px,transparent_1px),linear-gradient(90deg,rgba(255,255,255,0.03)_1px,transparent_1px)] bg-[size:40px_40px] [mask-image:radial-gradient(ellipse_at_center,black,transparent_80%)]" />
            </div>
          </div>

          {/* Generate button ALWAYS visible */}
          <div className="mt-4 flex items-center justify-center shrink-0">
            <button
              onClick={handleSynthesize}
              disabled={!canSynthesize}
              className={cn(
                "group relative px-8 py-3 bg-indigo-600 hover:bg-indigo-500 text-white rounded-full font-bold tracking-wide shadow-lg transition-all disabled:opacity-50 disabled:cursor-not-allowed overflow-hidden",
                canSynthesize && "hover:shadow-[0_0_20px_rgba(99,102,241,0.6)] hover:scale-[1.02]"
              )}
            >
              <span className="relative z-10 flex items-center gap-2">
                {isSynthesizing ? (
                  <>
                    <Zap className="w-4 h-4 animate-spin" />
                    SYNTHESIZING...
                  </>
                ) : (
                  <>
                    <Microscope className="w-4 h-4" />
                    SYNTHESIZE ANTIDOTE
                  </>
                )}
              </span>
              {!isSynthesizing && (
                <div className="absolute inset-0 bg-gradient-to-r from-transparent via-white/20 to-transparent -translate-x-full group-hover:animate-[shimmer_1s_infinite]" />
              )}
            </button>
          </div>
        </div>

        {/* Right console */}
        <div className="col-span-3 min-h-0 flex flex-col">
          <div className="bg-[var(--color-card-bg)] border border-[var(--color-card-border)] rounded-xl p-4 flex flex-col h-full min-h-0 shadow-lg relative overflow-hidden">
            <div className="absolute top-0 right-0 w-full h-1 bg-gradient-to-l from-cyan-500 to-indigo-500 opacity-50" />
            <h2 className="text-sm font-semibold text-slate-100 mb-4 flex items-center gap-2 shrink-0">
              <Terminal className="w-4 h-4 text-cyan-400" />
              NEUROSYMBOLIC REASONING
            </h2>

            {/* IMPORTANT: min-h-0 + overflow-y-auto enables scrolling */}
            <div className="flex-1 min-h-0 bg-black/50 rounded-lg p-4 font-mono text-xs overflow-y-auto space-y-2 border border-slate-800/50 shadow-inner">
              {logs.length === 0 && !isSynthesizing ? (
                <div className="h-full flex flex-col items-center justify-center text-slate-600 opacity-50">
                  <Box className="w-8 h-8 mb-2" />
                  <p>Awaiting Input...</p>
                  <p className="text-[10px] mt-2">Backend: {api.baseUrl}</p>
                  <p className="text-[10px] mt-1">Filter: Protein (recommended)</p>
                </div>
              ) : (
                logs.map((log, i) => (
                  <div key={i} className="flex items-start gap-2 animate-in slide-in-from-left-2 duration-200">
                    <span className="text-slate-500 shrink-0">{">"}</span>
                    <span
                      className={cn(
                        "break-words whitespace-pre-wrap",
                        log.includes("PASS") || log.includes("VICTORY")
                          ? "text-emerald-400"
                          : log.startsWith("ERROR")
                            ? "text-red-400"
                            : "text-cyan-300"
                      )}
                    >
                      {log}
                    </span>
                  </div>
                ))
              )}

              {isSynthesizing && (
                <div className="flex items-center gap-2 text-indigo-400 animate-pulse">
                  <span className="text-slate-500">{">"}</span>
                  <span className="w-2 h-4 bg-indigo-500 block" />
                </div>
              )}
            </div>
          </div>
        </div>
      </main>

      {/* Footer */}
      <footer className="h-16 shrink-0 bg-[var(--color-card-bg)] border-t border-[var(--color-card-border)] px-6 flex items-center justify-between z-50">
        <div className="flex items-center gap-8 w-full min-w-0">
          <MetricItem label="MODE" value={targetingMode.toUpperCase()} status="neutral" icon={<Layers className="w-3 h-3" />} />
          <div className="h-8 w-[1px] bg-slate-800 shrink-0" />
          <MetricItem label="TARGET" value={targetingMode === "library" ? selectedTarget || "—" : targetFile?.name || "—"} status="neutral" font="mono" />
          <div className="h-8 w-[1px] bg-slate-800 shrink-0" />
          <MetricItem label="OUTPUT" value={lastResult?.output_name ? lastResult.output_name : "—"} status={lastResult ? "good" : "neutral"} font="mono" icon={<CheckCircle className="w-3 h-3" />} />
        </div>

        <button
          onClick={() => setShowResultsModal(true)}
          className="flex items-center gap-2 px-4 py-2 bg-slate-800 hover:bg-slate-700 text-slate-200 rounded-lg text-xs font-medium transition-colors border border-slate-700 whitespace-nowrap"
        >
          <TableIcon className="w-4 h-4" />
          View Detailed Report
        </button>
      </footer>

      {/* Toast */}
      {showToast && (
        <div className="absolute top-20 left-1/2 -translate-x-1/2 bg-emerald-500/10 border border-emerald-500/50 text-emerald-400 px-6 py-3 rounded-full backdrop-blur-xl shadow-[0_0_30px_-5px_rgba(16,185,129,0.4)] flex items-center gap-3 animate-in fade-in slide-in-from-top-4 duration-300 z-50">
          <CheckCircle className="w-5 h-5" />
          <span className="font-semibold tracking-wide">SYNTHESIS SUCCESSFUL</span>
        </div>
      )}

      {/* Modal (placeholder UI) */}
      {showResultsModal && (
        <div className="absolute inset-0 z-[100] bg-black/60 backdrop-blur-sm flex items-center justify-center p-8 animate-in fade-in duration-200">
          <div className="bg-[var(--color-card-bg)] border border-[var(--color-card-border)] rounded-2xl w-full max-w-4xl shadow-2xl overflow-hidden flex flex-col max-h-[80vh]">
            <div className="p-6 border-b border-[var(--color-card-border)] flex items-center justify-between bg-slate-900/50">
              <div>
                <h3 className="text-lg font-bold text-white flex items-center gap-2">
                  <Activity className="w-5 h-5 text-indigo-400" />
                  Docking Results Analysis
                </h3>
                <p className="text-xs text-slate-400 mt-1">UI table placeholder. Hook real docking output later.</p>
              </div>
              <button onClick={() => setShowResultsModal(false)} className="p-2 hover:bg-slate-800 rounded-full text-slate-400 hover:text-white transition-colors">
                <X className="w-5 h-5" />
              </button>
            </div>

            <div className="overflow-auto p-0">
              <table className="w-full text-left border-collapse">
                <thead>
                  <tr className="bg-slate-900/80 text-xs uppercase tracking-wider text-slate-400 font-semibold">
                    <th className="p-4 border-b border-slate-800">CurPocket ID</th>
                    <th className="p-4 border-b border-slate-800 text-indigo-400">Vina Score</th>
                    <th className="p-4 border-b border-slate-800 text-cyan-400">Cavity Volume (Å³)</th>
                    <th className="p-4 border-b border-slate-800">Center (x, y, z)</th>
                    <th className="p-4 border-b border-slate-800">Docking Size (x, y, z)</th>
                    <th className="p-4 border-b border-slate-800">Action</th>
                  </tr>
                </thead>
                <tbody className="text-sm font-mono">
                  {VINA_RESULTS.map((row) => (
                    <tr key={row.id} className={cn("border-b border-slate-800/50 transition-colors", row.active ? "bg-emerald-500/5 hover:bg-emerald-500/10" : "hover:bg-slate-800/30")}>
                      <td className="p-4 font-bold text-slate-200 flex items-center gap-2">
                        <div className={cn("w-2 h-2 rounded-full", row.active ? "bg-emerald-500" : "border border-slate-600")} />
                        {row.id}
                      </td>
                      <td className="p-4 font-bold text-white">{row.score}</td>
                      <td className="p-4 text-slate-300">{row.volume}</td>
                      <td className="p-4 text-slate-400">{row.center}</td>
                      <td className="p-4 text-slate-400">{row.size}</td>
                      <td className="p-4">
                        <button className="text-xs text-indigo-400 hover:text-indigo-300 flex items-center gap-1">
                          Visualize <ChevronRight className="w-3 h-3" />
                        </button>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>

            <div className="p-4 bg-slate-900/30 border-t border-[var(--color-card-border)] flex justify-end">
              <button onClick={() => setShowResultsModal(false)} className="px-4 py-2 bg-indigo-600 hover:bg-indigo-500 text-white rounded-lg text-sm font-medium transition-colors">
                Close
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}

function MetricItem({
  label,
  value,
  sub,
  status = "neutral",
  icon,
  font = "sans",
}: {
  label: string;
  value: string;
  sub?: string;
  status?: "good" | "critical" | "neutral";
  icon?: React.ReactNode;
  font?: "sans" | "mono";
}) {
  const colorClass =
    {
      good: "text-emerald-400",
      critical: "text-indigo-400",
      neutral: "text-slate-200",
    }[status] || "text-slate-200";

  return (
    <div className="flex flex-col min-w-0">
      <span className="text-[10px] font-bold text-slate-500 tracking-wider mb-0.5 flex items-center gap-1">
        {icon} {label}
      </span>
      <div className="flex items-baseline gap-2 min-w-0">
        <span className={cn("text-lg font-semibold truncate", colorClass, font === "mono" && "font-mono")}>{value}</span>
        {sub && <span className="text-xs text-slate-500 hidden xl:inline-block">{sub}</span>}
      </div>
    </div>
  );
}