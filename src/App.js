 // src/App.js
import React, { useState, useEffect, useRef } from "react";
import * as tf from "@tensorflow/tfjs";

/*
  LeafLens - App.js
  - Put your TFJS export into: public/model/model.json (+ weight shards)
  - Put metadata.json into: public/model/metadata.json
  - metadata.json should contain labels in the correct order, e.g. { "labels": ["ant","bee","fly", ...] }
*/

const DEFAULT_THRESHOLD = 0.50; // 50% confidence

async function fetchLabelsFromMetadata() {
  try {
    const r = await fetch("/model/metadata.json");
    if (!r.ok) throw new Error("metadata.json not found");
    const md = await r.json();

    // Try common keys
    if (Array.isArray(md)) {
      // sometimes it's just an array of label strings
      return md;
    }
    if (md.labels && Array.isArray(md.labels)) return md.labels;
    if (md.class_names && Array.isArray(md.class_names)) return md.class_names;
    if (md.classNames && Array.isArray(md.classNames)) return md.classNames;
    if (md.classes && Array.isArray(md.classes)) return md.classes;

    // fallback: search top-level arrays of strings
    for (const k of Object.keys(md)) {
      if (Array.isArray(md[k]) && md[k].every((x) => typeof x === "string")) {
        return md[k];
      }
    }

    console.warn("metadata.json loaded but label array not found. Inspect file structure:", md);
    return null;
  } catch (err) {
    console.warn("Could not fetch /model/metadata.json:", err);
    return null;
  }
}

// Optional: iNaturalist fallback (uncomment and enable in code below if you want)
// async function identifyWithINaturalist(imageElement) {
//   try {
//     const blob = await (await fetch(imageElement.src)).blob();
//     const fd = new FormData();
//     fd.append("image", blob);
//     // Use the computer vision endpoint
//     const res = await fetch("https://api.inaturalist.org/v1/computervision/identifications", {
//       method: "POST",
//       body: fd
//     });
//     const json = await res.json();
//     // find best guess
//     if (json.results && json.results.length > 0) {
//       // this API returns predictions with taxon inside
//       return json.results[0].taxon?.name || null;
//     }
//     return null;
//   } catch (e) {
//     console.error("iNaturalist error:", e);
//     return null;
//   }
// }

export default function App() {
  const [model, setModel] = useState(null);
  const [labels, setLabels] = useState(null);
  const [loadingModel, setLoadingModel] = useState(false);
  const [imageSrc, setImageSrc] = useState(null);
  const [result, setResult] = useState(null); // { label, confidence, rawProbs, source }
  const [threshold, setThreshold] = useState(DEFAULT_THRESHOLD);

  const fileRef = useRef(null);
  const imgRef = useRef(null);

  // Load model + labels on mount
  useEffect(() => {
    let mounted = true;
    (async () => {
      setLoadingModel(true);
      try {
        const loadedLabels = await fetchLabelsFromMetadata();
        if (mounted && loadedLabels) setLabels(loadedLabels);

        // load the TFJS model from public/model/model.json
        const m = await tf.loadLayersModel("/model/model.json");

        // warm up
        try {
          const z = tf.zeros([1, 224, 224, 3]);
          const warm = m.predict(z);
          if (warm && warm.dispose) warm.dispose();
          z.dispose();
        } catch (e) {
          // ignore warm-up errors
        }

        if (mounted) setModel(m);
        console.log("Model loaded successfully.");
      } catch (err) {
        console.error("Failed to load model or labels:", err);
      } finally {
        if (mounted) setLoadingModel(false);
      }
    })();

    return () => {
      mounted = false;
      try {
        if (model) model.dispose();
      } catch (e) {}
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const onFileChange = (e) => {
    const f = e.target.files && e.target.files[0];
    if (!f) return;
    const reader = new FileReader();
    reader.onload = (ev) => {
      setImageSrc(ev.target.result);
      setResult(null);
    };
    reader.readAsDataURL(f);
  };

  const runPrediction = async () => {
    if (!model) {
      alert("Model not loaded yet.");
      return;
    }
    if (!imgRef.current) {
      alert("Please upload an image first.");
      return;
    }

    setResult(null);
    let tensor;
    try {
      tensor = tf.browser
        .fromPixels(imgRef.current)
        .resizeNearestNeighbor([224, 224])
        .toFloat()
        .div(255.0)
        .expandDims(0); // shape [1,224,224,3]

      let preds = model.predict(tensor);

      // If model returns logits (shape [1, N]) convert to probabilities
      if (preds.shape && preds.shape.length === 2) {
        preds = preds.softmax();
      }

      const data = await preds.data(); // Float32Array
      console.log("raw probabilities:", Array.from(data));

      // find top index + value
      let topIndex = 0;
      let topVal = data[0] ?? 0;
      for (let i = 1; i < data.length; i++) {
        if (data[i] > topVal) {
          topVal = data[i];
          topIndex = i;
        }
      }

      const labelFromMetadata = labels && labels[topIndex] ? labels[topIndex] : null;
      const labelToShow = labelFromMetadata || `Class ${topIndex}`;

      // If confidence >= threshold => trust model
      if (topVal >= threshold) {
        setResult({
          label: labelToShow,
          confidence: (topVal * 100).toFixed(2),
          rawProbs: Array.from(data),
          source: "Local Model"
        });
      } else {
        // OPTIONAL fallback: uncomment & enable identifyWithINaturalist(...) function at top
        // const iNatName = await identifyWithINaturalist(imgRef.current);
        // if (iNatName) {
        //   setResult({
        //     label: iNatName + " (iNaturalist)",
        //     confidence: (topVal * 100).toFixed(2),
        //     rawProbs: Array.from(data),
        //     source: "iNaturalist"
        //   });
        // } else {
        //   // show model's top guess but mark low confidence
        //   setResult({
        //     label: labelToShow + " (low confidence)",
        //     confidence: (topVal * 100).toFixed(2),
        //     rawProbs: Array.from(data),
        //     source: "Local Model (low confidence)"
        //   });
        // }

        // Default behavior without iNaturalist: show model guess but mark low confidence
        setResult({
          label: labelToShow + " (low confidence)",
          confidence: (topVal * 100).toFixed(2),
          rawProbs: Array.from(data),
          source: "Local Model (low confidence)"
        });
      }

      // cleanup
      if (preds.dispose && preds !== tensor) preds.dispose();
    } catch (err) {
      console.error("Prediction error:", err);
      alert("Prediction failed — check the console.");
    } finally {
      if (tensor) tensor.dispose && tensor.dispose();
    }
  };

  const onClear = () => {
    setImageSrc(null);
    setResult(null);
    if (fileRef.current) fileRef.current.value = "";
  };

  return (
    <div style={{ fontFamily: "Inter, Arial, sans-serif", padding: 20, background: "#f3f4f6", minHeight: "100vh" }}>
      <div style={{ maxWidth: 1100, margin: "0 auto", background: "#fff", borderRadius: 12, padding: 20, boxShadow: "0 8px 24px rgba(0,0,0,0.06)" }}>
        <header style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
          <div>
            <h1 style={{ margin: 0 }}>LeafLens — Insect Recognition</h1>
            <p style={{ margin: "6px 0 0 0", color: "#6b7280" }}>Model loaded from <code>/public/model/model.json</code></p>
          </div>
          <div style={{ textAlign: "right" }}>
            <div style={{ fontSize: 14, color: "#374151" }}>{loadingModel ? "Model: Loading..." : (model ? "Model: Loaded" : "Model: Not loaded")}</div>
            <div style={{ fontSize: 12, color: "#6b7280", marginTop: 6 }}>{labels ? `Labels: ${labels.length}` : "Labels: (metadata missing)"}</div>
          </div>
        </header>

        <section style={{ marginTop: 18, display: "flex", gap: 20 }}>
          <div style={{ flex: 1 }}>
            <div style={{ display: "flex", gap: 8, alignItems: "center" }}>
              <input ref={fileRef} type="file" accept="image/*" onChange={onFileChange} />
              <button onClick={runPrediction} disabled={!model || !imageSrc} style={{ padding: "8px 12px", borderRadius: 8, background: (model && imageSrc) ? "#2563eb" : "#94a3b8", color: "#fff", border: "none" }}>
                Predict
              </button>
              <button onClick={onClear} style={{ padding: "8px 12px", borderRadius: 8, background: "#fff", border: "1px solid #e6eef8" }}>
                Clear
              </button>

              <div style={{ marginLeft: "auto", display: "flex", gap: 12, alignItems: "center" }}>
                <div style={{ fontSize: 13, color: "#6b7280" }}>Confidence threshold</div>
                <input type="range" min="0" max="1" step="0.01" value={threshold} onChange={(e) => setThreshold(parseFloat(e.target.value))} />
                <div style={{ width: 48, textAlign: "right", fontSize: 13, color: "#374151" }}>{Math.round(threshold * 100)}%</div>
              </div>
            </div>

            <div style={{ marginTop: 16 }}>
              {imageSrc ? (
                <img ref={imgRef} src={imageSrc} alt="preview" style={{ width: "100%", borderRadius: 8, objectFit: "contain", maxHeight: 520 }} />
              ) : (
                <div style={{ width: "100%", height: 380, borderRadius: 8, background: "#eef2ff", display: "flex", alignItems: "center", justifyContent: "center", color: "#9ca3af" }}>
                  No image selected
                </div>
              )}
            </div>
          </div>

          <aside style={{ width: 360 }}>
            <div style={{ background: "#fff", padding: 12, borderRadius: 8, border: "1px solid #eef2ff" }}>
              <h3 style={{ marginTop: 0 }}>Prediction</h3>

              {result ? (
                <>
                  <p style={{ margin: "8px 0", fontSize: 16 }}><strong>{result.label}</strong></p>
                  <p style={{ margin: "6px 0", color: "#6b7280" }}>Confidence: <strong>{result.confidence}%</strong></p>
                  <p style={{ margin: "6px 0", color: "#6b7280" }}>Source: <strong>{result.source}</strong></p>

                  <details style={{ marginTop: 10 }}>
                    <summary style={{ cursor: "pointer" }}>Raw probabilities (debug)</summary>
                    <pre style={{ whiteSpace: "pre-wrap", fontSize: 12, marginTop: 8 }}>{JSON.stringify(result.rawProbs, null, 2)}</pre>
                  </details>
                </>
              ) : (
                <p style={{ color: "#6b7280" }}>No prediction yet. Upload an image and click Predict.</p>
              )}
            </div>

            <div style={{ marginTop: 12, background: "#fff", padding: 12, borderRadius: 8, border: "1px solid #eef2ff" }}>
              <h4 style={{ marginTop: 0 }}>Notes</h4>
              <ul style={{ paddingLeft: 18, marginTop: 8, color: "#6b7280" }}>
                <li>Labels are taken from <code>/public/model/metadata.json</code>.</li>
                <li>If model knows only a few classes, it cannot identify other insects—retrain with more classes/images.</li>
                <li>Enable iNaturalist fallback (commented) if you want external suggestions when the model is unsure.</li>
              </ul>
            </div>
          </aside>
        </section>
      </div>

      <p style={{ textAlign: "center", marginTop: 14, color: "#9ca3af" }}>Made with ❤️ • LeafLens</p>
    </div>
  );
}