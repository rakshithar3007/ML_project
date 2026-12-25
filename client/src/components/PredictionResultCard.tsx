import {
  AlertTriangle,
  BatteryCharging,
  CheckCircle2,
  CircuitBoard,
  ExternalLink,
  Keyboard,
  Leaf,
  Lightbulb,
  Mouse,
  Package,
  Recycle,
  ShieldAlert,
  Smartphone,
} from "lucide-react";
import type { PredictionResponse, RecyclingInfo } from "@/lib/api";

function getCategoryIcon(className: string) {
  switch (className) {
    case "Battery_Waste":
      return BatteryCharging;
    case "Mobile":
      return Smartphone;
    case "PCB":
      return CircuitBoard;
    case "Keyboard":
      return Keyboard;
    case "Mouse":
      return Mouse;
    case "Light_Bulb":
      return Lightbulb;
    case "Organic_Waste":
      return Leaf;
    case "Paper_Waste":
    case "Plastic_Waste":
    case "Glass_Waste":
    case "Metal_Waste":
      return Package;
    default:
      return Recycle;
  }
}

interface PredictionResultCardProps {
  prediction: PredictionResponse;
  recyclingInfo: RecyclingInfo | null;
}

export function PredictionResultCard({
  prediction,
  recyclingInfo,
}: PredictionResultCardProps) {
  const Icon = getCategoryIcon(prediction.predicted_class);
  const pct = Math.round(prediction.confidence * 1000) / 10;
  const isUncertain = prediction.confidence < 0.5;

  return (
    <div className="ewv-result-card" role="region" aria-label="Classification result">
      <div className="ewv-result-header">
        <div className="ewv-result-title-group">
          <span className="ewv-result-icon" aria-hidden="true">
            <Icon size={20} />
          </span>
          <div>
            <span className="micro-label" style={{ color: "rgba(217,249,157,0.75)" }}>
              PREDICTED CATEGORY · {prediction.model_name.toUpperCase()}
            </span>
            <h3 className="ewv-result-title">
              {prediction.predicted_class.replaceAll("_", " ")}
            </h3>
          </div>
        </div>
        <span className={`ewv-confidence-badge ${isUncertain ? "is-uncertain" : "is-confident"}`}>
          {isUncertain ? <AlertTriangle size={14} /> : <CheckCircle2 size={14} />}
          {pct.toFixed(1)}%
        </span>
      </div>

      {/* Animated Confidence Bar */}
      <div className="ewv-confidence-track" aria-label={`Confidence ${pct.toFixed(1)} percent`}>
        <div
          className={`ewv-confidence-fill ${isUncertain ? "is-uncertain" : ""}`}
          style={{ width: `${Math.min(100, Math.max(4, pct))}%` }}
        />
      </div>

      {isUncertain && (
        <div className="ewv-uncertainty-note">
          <AlertTriangle size={15} />
          <span>
            Uncertain prediction ({pct.toFixed(1)}% score). Try a clearer angle, better lighting, or a closer frame.
          </span>
        </div>
      )}

      {/* Top-3 Predictions Breakdown */}
      <div className="ewv-top3-list">
        {prediction.top_predictions.map((item, idx) => {
          const itemPct = Math.round(item.probability * 1000) / 10;
          return (
            <div key={item.class_name} className="ewv-top3-item">
              <div className="ewv-top3-row">
                <span>
                  {idx + 1}. {item.class_name.replaceAll("_", " ")}
                </span>
                <span>{itemPct.toFixed(1)}%</span>
              </div>
              <div className="ewv-top3-bar">
                <div style={{ width: `${Math.min(100, Math.max(2, itemPct))}%` }} />
              </div>
            </div>
          );
        })}
      </div>

      {/* Recycling & Safety Guidance */}
      {recyclingInfo && (
        <div className="ewv-recycling-box">
          <div className="ewv-recycling-item">
            <strong>Recommended Recycling</strong>
            <p>{recyclingInfo.recommended_recycling_method[0]}</p>
          </div>

          <div className="ewv-recycling-item is-safety">
            <strong>
              <ShieldAlert size={14} /> Safety Precaution
            </strong>
            <p>{recyclingInfo.safe_handling_instructions[0]}</p>
          </div>

          {recyclingInfo.potentially_recoverable_materials.length > 0 && (
            <div className="ewv-recycling-item">
              <strong>Potentially Recoverable Materials</strong>
              <p>{recyclingInfo.potentially_recoverable_materials[0]}</p>
            </div>
          )}

          <div className="ewv-recycling-item">
            <strong>Disposal Guidance</strong>
            <p>{recyclingInfo.disposal_guidance}</p>
          </div>

          {recyclingInfo.source_references.length > 0 && (
            <div className="ewv-source-links">
              {recyclingInfo.source_references.map((ref) => (
                <a
                  key={ref.url}
                  href={ref.url}
                  target="_blank"
                  rel="noopener noreferrer"
                >
                  {ref.title} <ExternalLink size={12} />
                </a>
              ))}
            </div>
          )}
        </div>
      )}
    </div>
  );
}
