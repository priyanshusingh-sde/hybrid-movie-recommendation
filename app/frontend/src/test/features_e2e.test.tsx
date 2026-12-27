import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter } from "react-router-dom";
import { vi } from "vitest";
import App from "../App";

const ALL_FLAGS = [
  { key: "feedback_v2", label: "Feedback v2", enabled: true, status: "demo-only", description: "" },
  { key: "discovery_slider", label: "Discovery slider", enabled: true, status: "evaluated", description: "" },
  { key: "mood_filters", label: "Mood filters", enabled: true, status: "demo-only", description: "" },
  { key: "nl_search", label: "NL Search", enabled: true, status: "demo-only", description: "" },
  { key: "group_recs", label: "Group recs", enabled: true, status: "demo-only", description: "" },
  { key: "taste_profile", label: "Taste profile", enabled: true, status: "demo-only", description: "" },
  { key: "trends_dashboard", label: "Trends", enabled: true, status: "evaluated", description: "" },
  { key: "admin_compare", label: "Admin compare", enabled: true, status: "evaluated", description: "" },
  { key: "surprise_me", label: "Surprise me", enabled: true, status: "demo-only", description: "" },
];

describe("9 feature-flagged UI capabilities", () => {
  it("renders and exercises NL search, Group, Taste Profile, Trends, Admin Models, Mood, Slider, Feedback, and Surprise Me", async () => {
    window.localStorage.setItem("hmr_access_token", "tok");
    const excluded = new Set<number>();

    const j = (data: unknown, status = 200) =>
      new Response(JSON.stringify(data), { status, headers: { "Content-Type": "application/json" } });

    const spy = vi.spyOn(globalThis, "fetch").mockImplementation(async (input, init) => {
      const url = new URL(typeof input === "string" ? input : input.toString(), "http://localhost:8000");
      const m = (init?.method ?? "GET").toUpperCase();

      if (url.pathname === "/api/v1/features") return j({ flags: ALL_FLAGS });
      if (url.pathname === "/api/v1/auth/me") {
        return j({
          id: 1, email: "a@b.com", username: "tester", preferred_genres: [],
          created_at: "2026-12-27T00:00:00Z", ratings_count: 8, watchlist_count: 0, hidden_count: excluded.size,
        });
      }
      if (url.pathname === "/api/v1/moods") {
        return j([{ key: "slow-burn", label: "Slow-Burn", tags: ["quiet"], genres: ["Sci-Fi"] }]);
      }
      if (url.pathname === "/api/v1/watchlist") return j({ items: [], total: 0, page: 1, page_size: 100, total_pages: 1 });
      if (url.pathname === "/api/v1/recommendations") {
        const pool = [
          { rank: 1, movie_id: 11, title: "Alpha Orbit", year: 2012, genres: ["Sci-Fi"], score: 2.0, has_overview: true, train_pop: 500, shrunk_mean: 4.1, reasons: [{ kind: "shap_signal", text: "ALS (+0.8)", detail: {} }] },
          { rank: 2, movie_id: 12, title: "Beta Drift", year: 2015, genres: ["Drama"], score: 1.7, has_overview: false, train_pop: 400, shrunk_mean: 3.9, reasons: [{ kind: "shap_signal", text: "EASE (+0.5)", detail: {} }] },
        ].filter((x) => !excluded.has(x.movie_id));
        return j({ items: pool, fallback_used: false, excluded_rated_count: 8, excluded_hidden_count: excluded.size, latency_ms: 28, bundle_version: "1.0.0", model_file: "lambdamart_model.txt" });
      }
      if (url.pathname === "/api/v1/feedback" && m === "POST") {
        const body = JSON.parse(String(init?.body ?? "{}"));
        if (body.action === "seen_it" || body.action === "not_interested") excluded.add(body.movie_id);
        return j({ id: 1, movie_id: body.movie_id, action: body.action, note: null, created_at: "2026-12-27T00:00:00Z" }, 201);
      }
      if (url.pathname === "/api/v1/recommendations/surprise") {
        return j({
          status: "demo-only", long_tail_threshold_pop: 150, popularity_percentile: 22.5,
          item: { rank: 18, movie_id: 99, title: "Quiet Nebula", year: 2004, genres: ["Sci-Fi", "Mystery"], score: 1.1, has_overview: true, train_pop: 85, shrunk_mean: 3.9, reasons: [{ kind: "shap_signal", text: "MiniLM (+0.4)", detail: {} }] },
        });
      }
      if (url.pathname === "/api/v1/search/semantic") {
        return j({
          status: "demo-only", query: "slow-burn space mystery", encoder_used: "all-MiniLM-L6-v2_cosine",
          items: [{ movie: { movie_id: 77, title: "Solaris Echo", year: 2002, genres: ["Sci-Fi", "Mystery"], has_overview: true, train_pop: 320, shrunk_mean: 4.0, top_tags: ["space"] }, score: 0.78 }],
        });
      }
      if (url.pathname === "/api/v1/group/recommendations") {
        return j({
          status: "demo-only", members: ["Alice", "Bob"], overlap_count: 1, avg_mean_spread: 0.25, least_misery_mean_spread: 0.1,
          average: [{ rank: 1, movie_id: 30, title: "Group Hit", year: 2010, genres: ["Action"], average_score: 0.85, least_misery_score: 0.7, fairness_spread: 0.3, member_scores: { Alice: 1.0, Bob: 0.7 }, train_pop: 900 }],
          least_misery: [{ rank: 1, movie_id: 31, title: "Fair Pick", year: 2008, genres: ["Drama"], average_score: 0.8, least_misery_score: 0.78, fairness_spread: 0.04, member_scores: { Alice: 0.82, Bob: 0.78 }, train_pop: 600 }],
        });
      }
      if (url.pathname === "/api/v1/taste-profile") {
        return j({
          status: "demo-only", total_ratings: 8, mean_rating: 4.2,
          genre_mix: [{ genre: "Sci-Fi", count: 5, share_pct: 62.5, liked_count: 4 }],
          favorite_eras: [{ decade: "2000s", count: 5, mean_rating: 4.3 }],
          drift_detector: { method: "JSD", js_divergence: 0.31, year_shift: 10.2, drift_detected: true, summary: "Shift to newer Sci-Fi.", older_count: 4, recent_count: 4, older_top_genres: ["Drama"], recent_top_genres: ["Sci-Fi"] },
        });
      }
      if (url.pathname === "/api/v1/trends") {
        return j({
          descriptive_only: true, status: "evaluated", dataset: "ml-20m", note: "Descriptive EDA only.",
          overview: { n_ratings: 20000263 }, rating_distribution: { "4.0": 5000000 }, yearly_ratings: [],
          genre_shrunk_means: [{ genre: "Film-Noir", count: 1000, shrunk_mean: 4.01 }],
          top_rising_tags: [{ tag: "atmospheric" }], top_falling_tags: [{ tag: "classic" }],
        });
      }
      if (url.pathname === "/api/v1/admin/models") {
        return j({
          status: "evaluated", protocol: "ML-20M test_s10k", source: "MASTER_RESULTS.md",
          models: [{ stage: "Stage 2", experiment: "E9", model: "E9_lgbm_lambdarank_5seed", "ndcg@10": 0.16058, ndcg_display: "0.16058", "recall@10": 0.13123, "recall@20": 0.20624, "coverage@10": 0.08179, "ild@10": 0.6684, "novelty@10": 9.859, "gini@10": 0.98435 }],
          pairwise_stats: [{ model_a: "E9", model_b: "E7a", mean_diff: 0.02358, ci_95_low: 0.0212, ci_95_high: 0.02618, p_holm: 1.6e-73, significant_0_05: true }],
        });
      }
      return j({ items: [], total: 0, page: 1, page_size: 20, total_pages: 1 });
    });

    const user = userEvent.setup();
    render(<MemoryRouter initialEntries={["/"]}><App /></MemoryRouter>);

    // 1. Home: MMR slider, Mood pill, Surprise me, Seen it removes movie
    expect((await screen.findAllByText("Alpha Orbit")).length).toBeGreaterThan(0);
    expect(screen.getByLabelText(/discovery \(mmr/i)).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Slow-Burn" })).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: /surprise me/i }));
    expect((await screen.findAllByText(/quiet nebula/i)).length).toBeGreaterThan(0);
    await user.click(screen.getAllByRole("button", { name: /seen alpha orbit/i })[0]);
    await waitFor(() => expect(screen.queryAllByText("Alpha Orbit")).toHaveLength(0));

    // 2. Natural-language semantic search
    await user.click(screen.getByRole("link", { name: /^search$/i }));
    await user.click(await screen.findByRole("tab", { name: /describe a vibe/i }));
    await user.type(screen.getByLabelText(/natural language/i), "slow-burn space mystery");
    await user.click(screen.getByRole("button", { name: /search vibes/i }));
    expect((await screen.findAllByText("Solaris Echo")).length).toBeGreaterThan(0);
    expect(screen.getByText(/all-minilm-l6-v2_cosine/i)).toBeInTheDocument();

    // 3. Group recommendations (Average vs Least-Misery)
    await user.click(screen.getByRole("button", { name: /^more$/i }));
    await user.click(screen.getByRole("menuitem", { name: /^group$/i }));
    await user.click(await screen.findByRole("button", { name: /compare average vs\. least-misery/i }));
    expect((await screen.findAllByText("Group Hit")).length).toBeGreaterThan(0);
    expect(screen.getAllByText("Fair Pick").length).toBeGreaterThan(0);

    // 4. Taste profile & drift detector
    await user.click(screen.getByRole("button", { name: /^more$/i }));
    await user.click(screen.getByRole("menuitem", { name: /^profile$/i }));
    expect(await screen.findByText(/taste drift detected/i)).toBeInTheDocument();

    // 5. Trends dashboard (evaluated)
    await user.click(screen.getByRole("button", { name: /^more$/i }));
    await user.click(screen.getByRole("menuitem", { name: /^trends$/i }));
    expect(await screen.findByText(/dataset trends dashboard/i)).toBeInTheDocument();
    expect(screen.getByText(/film-noir/i)).toBeInTheDocument();

    // 6. Admin model comparison (evaluated)
    await user.click(screen.getByRole("button", { name: /^more$/i }));
    await user.click(screen.getByRole("menuitem", { name: /^models$/i }));
    expect(await screen.findByText(/E9_lgbm_lambdarank_5seed/)).toBeInTheDocument();

    spy.mockRestore();
  });
});
