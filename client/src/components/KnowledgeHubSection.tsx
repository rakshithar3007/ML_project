import { useEffect, useMemo, useState } from "react";
import { BookOpen, ExternalLink, Loader2, Search, ShieldAlert, X } from "lucide-react";
import {
  fetchRecyclingCategories,
  fetchRecyclingInfo,
} from "@/lib/api";
import type { RecyclingCategorySummary, RecyclingInfo } from "@/lib/api";

export function KnowledgeHubSection() {
  const [categories, setCategories] = useState<RecyclingCategorySummary[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [query, setQuery] = useState("");
  const [selectedInfo, setSelectedInfo] = useState<RecyclingInfo | null>(null);
  const [detailLoading, setDetailLoading] = useState(false);

  useEffect(() => {
    let active = true;
    fetchRecyclingCategories()
      .then((res) => {
        if (active) {
          setCategories(res.categories);
          setError(null);
        }
      })
      .catch((err) => {
        if (active) {
          setError(err instanceof Error ? err.message : "Backend knowledge base unavailable.");
        }
      })
      .finally(() => {
        if (active) setLoading(false);
      });
    return () => {
      active = false;
    };
  }, []);

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase();
    if (!q) return categories;
    return categories.filter(
      (c) =>
        c.display_name.toLowerCase().includes(q) ||
        c.class_name.toLowerCase().includes(q) ||
        c.category_description.toLowerCase().includes(q)
    );
  }, [categories, query]);

  const handleSelectCategory = async (className: string) => {
    setDetailLoading(true);
    try {
      const info = await fetchRecyclingInfo(className);
      setSelectedInfo(info);
    } catch {
      // keep UI clean
    } finally {
      setDetailLoading(false);
    }
  };

  return (
    <section className="ewv-knowledge-section" id="knowledge">
      <div className="section-wrap">
        <div className="ewv-knowledge-header">
          <div>
            <div className="eyebrow eyebrow-dark">
              <span className="eyebrow-number">04</span> RECYCLING KNOWLEDGE HUB
            </div>
            <h2>
              Responsible disposal,
              <br />
              <span>by material stream.</span>
            </h2>
          </div>

          <div className="ewv-search-wrap">
            <Search size={15} />
            <input
              type="search"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              placeholder="Search 12 waste categories..."
              aria-label="Search recycling categories"
            />
          </div>
        </div>

        {loading && (
          <div className="ewv-empty-state">
            <Loader2 size={20} className="animate-spin" /> Loading recycling knowledge base...
          </div>
        )}

        {!loading && error && (
          <div className="ewv-empty-state">
            <BookOpen size={20} /> Unable to load categories ({error}). Start the FastAPI backend to browse live recycling guides.
          </div>
        )}

        {!loading && !error && filtered.length === 0 && (
          <div className="ewv-empty-state">
            No categories match &ldquo;{query}&rdquo;.
          </div>
        )}

        {!loading && !error && filtered.length > 0 && (
          <div className="ewv-knowledge-grid">
            {filtered.map((cat) => {
              const isSelected = selectedInfo?.class_name === cat.class_name;
              return (
                <button
                  key={cat.class_name}
                  type="button"
                  className={`ewv-knowledge-card ${isSelected ? "is-selected" : ""}`}
                  onClick={() => handleSelectCategory(cat.class_name)}
                >
                  <span className="micro-label">{cat.class_name.replaceAll("_", " ")}</span>
                  <h3>{cat.display_name}</h3>
                  <p>{cat.category_description}</p>
                </button>
              );
            })}
          </div>
        )}

        {(detailLoading || selectedInfo) && (
          <div className="ewv-knowledge-detail" role="region" aria-label="Selected category recycling details">
            {detailLoading ? (
              <div style={{ display: "flex", alignItems: "center", gap: "0.5rem" }}>
                <Loader2 size={16} className="animate-spin" /> Loading category guidance...
              </div>
            ) : (
              selectedInfo && (
                <>
                  <div className="ewv-detail-top">
                    <div>
                      <span className="micro-label">{selectedInfo.class_name}</span>
                      <h3>{selectedInfo.display_name}</h3>
                    </div>
                    <button
                      type="button"
                      className="ewv-close-btn"
                      onClick={() => setSelectedInfo(null)}
                      aria-label="Close category details"
                    >
                      <X size={16} />
                    </button>
                  </div>

                  <div className="ewv-detail-grid">
                    <div>
                      <h4>Recommended Recycling</h4>
                      <ul>
                        {selectedInfo.recommended_recycling_method.map((item) => (
                          <li key={item}>{item}</li>
                        ))}
                      </ul>
                      <h4>Safe Handling</h4>
                      <ul>
                        {selectedInfo.safe_handling_instructions.map((item) => (
                          <li key={item}>{item}</li>
                        ))}
                      </ul>
                    </div>
                    <div>
                      <h4>
                        <ShieldAlert size={14} style={{ display: "inline", marginRight: "4px" }} />
                        Actions to Avoid
                      </h4>
                      <ul>
                        {selectedInfo.items_or_actions_to_avoid.map((item) => (
                          <li key={item}>{item}</li>
                        ))}
                      </ul>
                      <h4>Disposal Guidance</h4>
                      <p>{selectedInfo.disposal_guidance}</p>
                      <div className="ewv-detail-sources">
                        {selectedInfo.source_references.map((ref) => (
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
                    </div>
                  </div>
                </>
              )
            )}
          </div>
        )}
      </div>
    </section>
  );
}
