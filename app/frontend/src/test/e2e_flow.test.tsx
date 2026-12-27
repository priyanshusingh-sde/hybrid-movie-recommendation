import { render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter } from "react-router-dom";
import { vi } from "vitest";
import App from "../App";
import type { MovieCard, RecommendationOut } from "../api/types";

const STARTER_MOVIES: MovieCard[] = Array.from({ length: 12 }, (_, i) => ({
  movie_id: 100 + i,
  title: `Starter Film ${i + 1}`,
  year: 1995 + i,
  genres: i % 2 === 0 ? ["Sci-Fi", "Action"] : ["Drama", "Thriller"],
  has_overview: i < 2,
  train_pop: 5000 - i * 100,
  shrunk_mean: 4.1,
  top_tags: ["classic", "favorite"],
}));

const BASE_RECS: RecommendationOut[] = [
  {
    rank: 1,
    movie_id: 501,
    title: "Star Odyssey",
    year: 2010,
    genres: ["Sci-Fi", "Adventure"],
    score: 2.31,
    has_overview: true,
    train_pop: 4200,
    shrunk_mean: 4.35,
    reasons: [
      { kind: "closest_liked_movie", text: "Close to Starter Film 1 (1995) (cosine 0.87)", detail: {} },
      { kind: "shared_genres_and_tags", text: "Shares genres (Sci-Fi) & tags (classic)", detail: {} },
      { kind: "shap_signal", text: "Strong latent-factor match (ALS) (+0.92 SHAP)", detail: {} },
    ],
  },
  {
    rank: 2,
    movie_id: 502,
    title: "Quantum Drift",
    year: 2014,
    genres: ["Sci-Fi", "Thriller"],
    score: 1.94,
    has_overview: false,
    train_pop: 3100,
    shrunk_mean: 4.02,
    reasons: [
      { kind: "closest_liked_movie", text: "Close to Starter Film 3 (1997) (cosine 0.74)", detail: {} },
      { kind: "shap_signal", text: "Strong collaborative match (EASE) (+0.61 SHAP)", detail: {} },
    ],
  },
];

describe("End-to-end user journey", () => {
  it("signs up, rates 10 movies with half stars, gets recommendations, opens Why This Movie, and gives feedback", async () => {
    const ratingsStore = new Map<number, number>();
    const hiddenSet = new Set<number>();
    const feedbackLog: Array<{ movie_id: number; action: string }> = [];
    let currentUser = {
      id: 7,
      email: "newbie@example.com",
      username: "newbie_fan",
      preferred_genres: ["Sci-Fi"],
      created_at: "2026-12-27T10:00:00Z",
      ratings_count: 0,
      watchlist_count: 0,
      hidden_count: 0,
    };

    const jsonRes = (data: unknown, status = 200) =>
      new Response(JSON.stringify(data), {
        status,
        headers: { "Content-Type": "application/json" },
      });

    const fetchMock = vi.spyOn(globalThis, "fetch").mockImplementation(async (input, init) => {
      const url = new URL(typeof input === "string" ? input : input.toString(), "http://localhost:8000");
      const method = (init?.method ?? "GET").toUpperCase();

      if (url.pathname === "/api/v1/auth/register" && method === "POST") {
        return jsonRes({
          access_token: "fake-jwt-token",
          token_type: "bearer",
          expires_in_seconds: 3600,
          user: currentUser,
        }, 201);
      }
      if (url.pathname === "/api/v1/auth/me" && method === "GET") {
        return jsonRes({
          ...currentUser,
          ratings_count: ratingsStore.size,
          hidden_count: hiddenSet.size,
        });
      }
      if (url.pathname === "/api/v1/onboarding") {
        return jsonRes(STARTER_MOVIES);
      }
      if (url.pathname === "/api/v1/ratings" && method === "GET") {
        return jsonRes({
          items: Array.from(ratingsStore.entries()).map(([movie_id, rating]) => ({
            movie_id,
            rating,
            updated_at: "2026-12-27T10:05:00Z",
            movie: STARTER_MOVIES.find((m) => m.movie_id === movie_id) ?? STARTER_MOVIES[0],
          })),
          total: ratingsStore.size,
          page: 1,
          page_size: 50,
          total_pages: 1,
        });
      }
      if (url.pathname === "/api/v1/ratings" && method === "POST") {
        const body = JSON.parse(String(init?.body ?? "{}"));
        ratingsStore.set(body.movie_id, body.rating);
        currentUser = { ...currentUser, ratings_count: ratingsStore.size };
        return jsonRes({
          movie_id: body.movie_id,
          rating: body.rating,
          updated_at: "2026-12-27T10:05:00Z",
          movie: STARTER_MOVIES.find((m) => m.movie_id === body.movie_id) ?? STARTER_MOVIES[0],
        }, 201);
      }
      if (url.pathname === "/api/v1/watchlist" && method === "GET") {
        return jsonRes({ items: [], total: 0, page: 1, page_size: 100, total_pages: 1 });
      }
      if (url.pathname === "/api/v1/recommendations" && method === "GET") {
        const items = BASE_RECS.filter((r) => !hiddenSet.has(r.movie_id) && !ratingsStore.has(r.movie_id));
        return jsonRes({
          items,
          fallback_used: ratingsStore.size === 0,
          excluded_rated_count: ratingsStore.size,
          excluded_hidden_count: hiddenSet.size,
          latency_ms: 42.3,
          bundle_version: "1.0.0",
          model_file: "lambdamart_model.txt",
        });
      }
      if (url.pathname === "/api/v1/feedback" && method === "POST") {
        const body = JSON.parse(String(init?.body ?? "{}"));
        feedbackLog.push({ movie_id: body.movie_id, action: body.action });
        if (body.action === "hide") hiddenSet.add(body.movie_id);
        return jsonRes({
          id: feedbackLog.length,
          movie_id: body.movie_id,
          action: body.action,
          note: null,
          created_at: "2026-12-27T10:10:00Z",
        }, 201);
      }
      if (url.pathname === "/api/v1/model/info") {
        return jsonRes({
          bundle_version: "1.0.0",
          dataset_name: "ml-20m",
          n_items: 27278,
          n_users_trained: 138493,
          active_model_file: "lambdamart_model.txt",
          uses_demographics: false,
          n_features: 82,
          slot_names: ["ease", "implicit_als"],
          total_size_mb: 91.06,
          created_at_utc: "2026-12-27T10:00:00Z",
          headline_metrics_note: "Headline protocol note.",
        });
      }
      if (url.pathname === "/api/v1/trends") {
        return jsonRes({
          descriptive_only: true,
          dataset: "ml-20m",
          note: "Descriptive only.",
          overview: {},
          rating_distribution: {},
          yearly_ratings: [],
          genre_shrunk_means: [{ genre: "Drama", count: 1000, shrunk_mean: 3.9 }],
          top_rising_tags: [],
          top_falling_tags: [],
        });
      }
      return jsonRes({ error: { code: "not_found", message: `Unmocked ${url.pathname}` } }, 404);
    });

    const user = userEvent.setup();
    render(
      <MemoryRouter initialEntries={["/auth"]}>
        <App />
      </MemoryRouter>
    );

    // 1. Sign up
    await user.click(screen.getByRole("tab", { name: /sign up/i }));
    await user.type(screen.getByLabelText(/email/i), "newbie@example.com");
    await user.type(screen.getByLabelText(/username/i), "newbie_fan");
    await user.type(screen.getByLabelText(/password/i), "SuperSecret!123");
    await user.click(screen.getByRole("button", { name: /create account/i }));

    // 2. Onboarding: rate 10 starter movies with half stars (e.g. 4.5)
    expect(await screen.findByText(/rate at least 10 movies/i)).toBeInTheDocument();
    const cta = screen.getByRole("button", { name: /get recommendations/i });
    expect(cta).toBeDisabled();

    for (let i = 1; i <= 10; i++) {
      const starBtn = await screen.findByRole("radio", {
        name: `Rate Starter Film ${i} 4.5 stars`,
      });
      await user.click(starBtn);
    }

    await waitFor(() => expect(cta).toBeEnabled());
    expect(ratingsStore.size).toBe(10);

    // 3. Get personalized recommendations list
    await user.click(cta);
    expect((await screen.findAllByText("Star Odyssey")).length).toBeGreaterThan(0);
    expect(screen.getAllByText("Quantum Drift").length).toBeGreaterThan(0);

    // Verify generated title card has descriptive alt text
    expect(
      screen.getAllByRole("img", { name: /generated title card for star odyssey/i }).length
    ).toBeGreaterThan(0);

    // 4. Open "Why this movie" modal & verify truthful reasons
    const whyButtons = screen.getAllByRole("button", { name: /why this movie/i });
    await user.click(whyButtons[0]);
    const dialog = await screen.findByRole("dialog");
    expect(within(dialog).getByText(/close to starter film 1/i)).toBeInTheDocument();
    expect(within(dialog).getByText(/\+0.92 shap/i)).toBeInTheDocument();
    await user.click(within(dialog).getByRole("button", { name: /close explanation dialog/i }));

    // 5. Give thumbs_up and hide feedback -> verify refresh removes hidden movie!
    await user.click(screen.getAllByRole("button", { name: /thumbs up star odyssey/i })[0]);
    await user.click(screen.getAllByRole("button", { name: /hide star odyssey/i })[0]);

    await waitFor(() => {
      expect(screen.queryAllByText("Star Odyssey")).toHaveLength(0);
    });
    expect(feedbackLog).toEqual([
      { movie_id: 501, action: "thumbs_up" },
      { movie_id: 501, action: "hide" },
    ]);
    expect(screen.getAllByText("Quantum Drift").length).toBeGreaterThan(0);

    // 6. Privacy & About screen displays MovieLens citation and Wikipedia CC BY-SA 4.0
    await user.click(screen.getByRole("link", { name: /privacy & about/i }));
    expect(await screen.findByText(/harper and joseph a\. konstan/i)).toBeInTheDocument();
    expect(screen.getAllByText(/cc by-sa 4\.0/i).length).toBeGreaterThan(0);
    expect(screen.getByText(/no tmdb posters or text/i)).toBeInTheDocument();

    fetchMock.mockRestore();
  });
});
