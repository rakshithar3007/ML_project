export const API_BASE_URL = (
  import.meta.env.VITE_API_BASE_URL || "http://127.0.0.1:8001"
).replace(/\/+$/, "");

export interface TopPrediction {
  class_name: string;
  probability: number;
}

export interface PredictionResponse {
  success: boolean;
  predicted_class: string;
  confidence: number;
  top_predictions: TopPrediction[];
  model_name: string;
  message: string;
}

export interface SourceReference {
  title: string;
  url: string;
}

export interface RecyclingInfo {
  class_name: string;
  display_name: string;
  category_description: string;
  common_examples: string[];
  potentially_recoverable_materials: string[];
  reusable_components: string[];
  recommended_recycling_method: string[];
  safe_handling_instructions: string[];
  environmental_concerns: string[];
  items_or_actions_to_avoid: string[];
  disposal_guidance: string;
  source_references: SourceReference[];
  disclaimer: string;
}

export interface RecyclingCategorySummary {
  class_name: string;
  display_name: string;
  category_description: string;
}

export interface AnalyticsSummary {
  total_predictions: number;
  unique_predicted_categories: number;
  most_frequent_category: string | null;
  average_confidence: number;
  average_inference_time_ms: number;
  predictions_today: number;
  note: string;
}

export interface CategoryDistributionItem {
  class_name: string;
  count: number;
  percentage: number;
}

export interface TrendPoint {
  period: string;
  count: number;
}

export interface HistoryItem {
  id: number;
  predicted_class: string;
  confidence: number;
  model_name: string;
  inference_time_ms: number;
  created_at: string;
}

async function handleResponse<T>(res: Response): Promise<T> {
  if (!res.ok) {
    let detail = `Request failed (${res.status})`;
    try {
      const data = await res.json();
      if (data?.detail) detail = String(data.detail);
    } catch {
      // ignore non-JSON error bodies
    }
    throw new Error(detail);
  }
  return res.json() as Promise<T>;
}

export async function predictEwasteImage(file: File): Promise<PredictionResponse> {
  const formData = new FormData();
  formData.append("file", file);
  const res = await fetch(`${API_BASE_URL}/api/predict`, {
    method: "POST",
    body: formData,
  });
  return handleResponse<PredictionResponse>(res);
}

export async function fetchRecyclingCategories(): Promise<{
  total_categories: number;
  categories: RecyclingCategorySummary[];
}> {
  const res = await fetch(`${API_BASE_URL}/api/recycling-info`);
  return handleResponse(res);
}

export async function fetchRecyclingInfo(className: string): Promise<RecyclingInfo> {
  const res = await fetch(
    `${API_BASE_URL}/api/recycling-info/${encodeURIComponent(className)}`
  );
  return handleResponse<RecyclingInfo>(res);
}

export async function fetchRecommendations(predictedClass: string): Promise<{
  success: boolean;
  predicted_class: string;
  category_info: RecyclingInfo;
  message: string;
}> {
  const res = await fetch(`${API_BASE_URL}/api/recommendations`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ predicted_class: predictedClass }),
  });
  return handleResponse(res);
}

export async function fetchAdminAnalyticsAndHistory(adminKey: string): Promise<{
  summary: AnalyticsSummary;
  distribution: { total_predictions: number; categories: CategoryDistributionItem[] };
  trends: { daily_trends: TrendPoint[] };
  history: { total_count: number; items: HistoryItem[] };
}> {
  const headers = { "X-Admin-API-Key": adminKey };
  const [summaryRes, distRes, trendsRes, historyRes] = await Promise.all([
    fetch(`${API_BASE_URL}/api/analytics/summary`, { headers }),
    fetch(`${API_BASE_URL}/api/analytics/category-distribution`, { headers }),
    fetch(`${API_BASE_URL}/api/analytics/trends`, { headers }),
    fetch(`${API_BASE_URL}/api/history?page=1&page_size=5`, { headers }),
  ]);

  return {
    summary: await handleResponse(summaryRes),
    distribution: await handleResponse(distRes),
    trends: await handleResponse(trendsRes),
    history: await handleResponse(historyRes),
  };
}
