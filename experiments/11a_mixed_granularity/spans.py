"""Fast GPU-vectorized first-token span index and hard-decoy menu samplers for Experiment 11a.

Guarantees:
  - Train SpanIndex is built STRICTLY from train chunks; Val SpanIndex is built STRICTLY from
    val chunks (zero train/val decoy leakage).
  - Real spans exclude PAD=0 and EOS=2 so decoys are coherent in-story continuations.
  - Hard negatives per cut and length L:
      * 5 same-first-token real spans (kills the 1-token seam shortcut)
      * 5 right-prefix / wrong-tail spans (true[:L//2] + locally fluent wrong real tail
        following true[L//2 - 1] for L >= 3, or empirical wrong tok1 for L = 2)
      * 5 empirical random real spans
  - Exact-string deduplication against truth (both mask during fast GPU training and active
    distinctness filtering when constructing fixed eval menus).
"""
import numpy as np
import torch

PAD, UNK, EOS = 0, 1, 2


class SpanIndex:
    """CSR first_token -> real-span pool + empirical random real-span pool."""

    def __init__(
        self,
        chunks_np: np.ndarray,
        vocab_size: int,
        max_len: int = 8,
        cap_per_tok: int = 512,
        rand_pool_size: int = 500_000,
        seed: int = 1234,
        device: torch.device | None = None,
    ):
        self.vocab_size = int(vocab_size)
        self.max_len = int(max_len)
        rng = np.random.default_rng(seed)

        chunks_np = np.asarray(chunks_np, dtype=np.int16)
        M, C = chunks_np.shape
        W = C - max_len + 1
        assert W > 0

        # Shuffle chunk rows so capping at cap_per_tok samples uniformly across stories
        row_perm = rng.permutation(M)
        shuf = chunks_np[row_perm]

        # Valid span starts: no PAD (0) or EOS (2) anywhere in [c, c + max_len)
        bad = (shuf == PAD) | (shuf == EOS)
        bad_cs = np.zeros((M, C + 1), dtype=np.int32)
        np.cumsum(bad, axis=1, out=bad_cs[:, 1:])
        valid_start = (bad_cs[:, max_len : max_len + W] - bad_cs[:, :W]) == 0

        vr, vc = np.nonzero(valid_start)
        n_valid = len(vr)
        assert n_valid > 0, "No valid spans found in chunks!"

        # Empirical random real-span pool (preserving exact corpus span distribution)
        n_rand = min(rand_pool_size, n_valid)
        rand_sel = rng.choice(n_valid, size=n_rand, replace=False) if n_valid > n_rand else np.arange(n_valid)
        offsets_L = np.arange(max_len, dtype=np.int64)[None, :]
        rand_spans_np = shuf[vr[rand_sel, None], vc[rand_sel, None] + offsets_L]  # (n_rand, max_len) int16

        # Group by first_token via argsort, capping each token to cap_per_tok entries
        first_toks = shuf[vr, vc].astype(np.int32)
        order = np.argsort(first_toks, kind="quicksort")
        counts_all = np.bincount(first_toks, minlength=vocab_size)
        starts_all = np.zeros(vocab_size, dtype=np.int64)
        np.cumsum(counts_all[:-1], out=starts_all[1:])

        capped_counts = np.minimum(counts_all, cap_per_tok).astype(np.int64)
        tok_offset_np = np.zeros(vocab_size, dtype=np.int64)
        np.cumsum(capped_counts[:-1], out=tok_offset_np[1:])
        total_pool = int(capped_counts.sum())

        sel_idx = np.empty(total_pool, dtype=np.int64)
        for v in range(vocab_size):
            c_v = int(capped_counts[v])
            if c_v == 0:
                continue
            s_v = int(starts_all[v])
            o_v = int(tok_offset_np[v])
            sel_idx[o_v : o_v + c_v] = order[s_v : s_v + c_v]

        pool_r = vr[sel_idx]
        pool_c = vc[sel_idx]
        pool_spans_np = shuf[pool_r[:, None], pool_c[:, None] + offsets_L]  # (total_pool, max_len) int16

        # Keep CPU copies for exact eval menu construction
        self.pool_spans_np = pool_spans_np
        self.tok_offset_np = tok_offset_np
        self.tok_count_np = capped_counts
        self.rand_spans_np = rand_spans_np

        if device is not None:
            self.pool_spans = torch.from_numpy(pool_spans_np).to(device)
            self.tok_offset = torch.from_numpy(tok_offset_np).to(device)
            self.tok_count = torch.from_numpy(capped_counts).to(device)
            self.rand_spans = torch.from_numpy(rand_spans_np).to(device)
            self.device = device
        else:
            self.pool_spans = None
            self.tok_offset = None
            self.tok_count = None
            self.rand_spans = None
            self.device = None

    def stats_str(self) -> str:
        covered = int((self.tok_count_np > 0).sum())
        ge5 = int((self.tok_count_np >= 5).sum())
        return (
            f"SpanIndex(max_L={self.max_len}, pool={len(self.pool_spans_np):,}, "
            f"rand={len(self.rand_spans_np):,}, vocab_cov={covered}/{self.vocab_size}, >=5={ge5})"
        )

    def _sample_by_first_tok_gpu(
        self,
        key_tok: torch.Tensor,
        n_draws: int,
        span_slice_start: int,
        span_slice_end: int,
        gen: torch.Generator,
    ) -> torch.Tensor:
        """Vectorized GPU sampling of `n_draws` spans starting with `key_tok`."""
        N = key_tok.shape[0]
        device = key_tok.device
        cnt = self.tok_count[key_tok]  # (N,)
        off = self.tok_offset[key_tok]  # (N,)
        u = torch.rand((N, n_draws), device=device, generator=gen)
        rel = (u * cnt.clamp(min=1).unsqueeze(1).float()).long()
        rel = torch.minimum(rel, (cnt.clamp(min=1) - 1).unsqueeze(1))
        idx = off.unsqueeze(1) + rel
        has_pool = (cnt > 0).unsqueeze(1)
        if not has_pool.all():
            fb = torch.randint(0, self.pool_spans.shape[0], (N, n_draws), device=device, generator=gen)
            idx = torch.where(has_pool, idx, fb)
        return self.pool_spans[idx, span_slice_start:span_slice_end].long()

    def sample_train_menus_gpu(
        self,
        true_span: torch.Tensor,
        L: int,
        n_same: int = 5,
        n_tail: int = 5,
        n_rand: int = 5,
        gen: torch.Generator | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Build (N, 1 + n_same + n_tail + n_rand, L) training menus + labels + dedup mask on GPU.

        true_span: (N, L) int64
        Returns:
          cands: (N, K, L) int64 (slot 0 = truth)
          labels: (N, K) float32 (1 at slot 0, 0 elsewhere)
          valid_mask: (N, K) bool (False if a decoy equals true_span token-for-token)
        """
        N = true_span.shape[0]
        device = true_span.device
        assert L <= self.max_len

        # 1) Same-first-token real spans (N, n_same, L)
        same_first = self._sample_by_first_tok_gpu(true_span[:, 0], n_same, 0, L, gen)

        # 2) Right-prefix / wrong-tail spans (N, n_tail, L)
        half = L // 2
        tail_len = L - half
        prefix = true_span[:, :half].unsqueeze(1).expand(N, n_tail, half)
        if L == 2:
            # For L=2, same_first already provides 5 fluent corpus bigrams starting with tok0.
            # Pair true tok0 with empirical corpus tokens so rare/fixed bigrams (e.g. "Once upon")
            # still get non-colliding wrong-second-token negatives.
            r_idx = torch.randint(0, self.rand_spans.shape[0], (N, n_tail), device=device, generator=gen)
            wrong_tail = self.rand_spans[r_idx, :1].long()  # (N, n_tail, 1)
        else:
            # Seam-matched real continuation following prefix[-1] -> locally fluent across L//2 splice!
            seam_tok = true_span[:, half - 1]
            wrong_tail = self._sample_by_first_tok_gpu(seam_tok, n_tail, 1, 1 + tail_len, gen)
        rp_wt = torch.cat([prefix, wrong_tail], dim=-1)  # (N, n_tail, L)

        # 3) Empirical random real spans (N, n_rand, L)
        rand_idx = torch.randint(0, self.rand_spans.shape[0], (N, n_rand), device=device, generator=gen)
        rand_neg = self.rand_spans[rand_idx, :L].long()

        cands = torch.cat([true_span.unsqueeze(1), same_first, rp_wt, rand_neg], dim=1)  # (N, K, L)
        K = cands.shape[1]
        labels = torch.zeros((N, K), dtype=torch.float32, device=device)
        labels[:, 0] = 1.0

        # Exact-string deduplication mask against truth
        same_as_truth = (cands[:, 1:, :] == true_span.unsqueeze(1)).all(dim=-1)  # (N, K-1)
        valid_mask = torch.ones((N, K), dtype=torch.bool, device=device)
        valid_mask[:, 1:] = ~same_as_truth
        return cands, labels, valid_mask

    # ---- CPU helpers for clean, zero-collision held-out evaluation menus ----

    def _draw_distinct_cpu(
        self,
        key_tok: int,
        n_draws: int,
        slice_start: int,
        slice_end: int,
        forbidden: set[tuple[int, ...]],
        rng: np.random.Generator,
        prefix_tuple: tuple[int, ...] = (),
    ) -> tuple[list[tuple[int, ...]], int]:
        """Draw up to n_draws distinct tuples from pool[key_tok] not in `forbidden`.
        Falls back to rand_spans if pool has fewer distinct options than n_draws.
        Returns (chosen_list, n_from_key_pool)."""
        out = []
        used = set(forbidden)
        c = int(self.tok_count_np[key_tok])
        o = int(self.tok_offset_np[key_tok])
        n_pool_hits = 0

        if c > 0:
            # Try up to min(c, max(40, n_draws * 8)) random draws from the token's pool
            n_try = min(c, max(40, n_draws * 8))
            idxs = rng.choice(c, size=n_try, replace=False) if c > n_try else rng.permutation(c)
            for rel in idxs:
                tail = tuple(int(x) for x in self.pool_spans_np[o + int(rel), slice_start:slice_end])
                cand = prefix_tuple + tail
                if cand not in used:
                    used.add(cand)
                    out.append(cand)
                    n_pool_hits += 1
                    if len(out) == n_draws:
                        return out, n_pool_hits

        # Fallback to empirical random spans for any remaining slots
        n_rand_pool = len(self.rand_spans_np)
        tail_len = slice_end - slice_start
        for _ in range(200):
            if len(out) == n_draws:
                break
            r = int(rng.integers(0, n_rand_pool))
            tail = tuple(int(x) for x in self.rand_spans_np[r, :tail_len])
            cand = prefix_tuple + tail
            if cand not in used:
                used.add(cand)
                out.append(cand)
        assert len(out) == n_draws, f"Failed to draw {n_draws} distinct spans!"
        return out, n_pool_hits

    def build_eval_16_menus(
        self,
        true_spans_np: np.ndarray,
        L: int,
        seed: int = 2026,
    ) -> tuple[np.ndarray, dict]:
        """Build clean, strictly deduplicated 16-option eval menus (N, 16, L) on CPU.
        Layout: slot 0 = truth, 1..5 = same-first, 6..10 = right-prefix/wrong-tail, 11..15 = random.
        """
        rng = np.random.default_rng(seed + L * 97)
        N = len(true_spans_np)
        menus = np.zeros((N, 16, L), dtype=np.int64)
        half = L // 2
        tail_len = L - half
        n_rand_pool = len(self.rand_spans_np)
        same_pool_hits = 0
        tail_pool_hits = 0

        for i in range(N):
            truth = tuple(int(x) for x in true_spans_np[i, :L])
            menus[i, 0] = truth
            forb = {truth}

            # 1..5: same-first-token
            sf, h_sf = self._draw_distinct_cpu(truth[0], 5, 0, L, forb, rng)
            same_pool_hits += h_sf
            for j, sp in enumerate(sf):
                menus[i, 1 + j] = sp
                forb.add(sp)

            # 6..10: right-prefix / wrong-tail
            pref = truth[:half]
            if L == 2:
                wt = []
                for _ in range(200):
                    if len(wt) == 5:
                        break
                    r = int(rng.integers(0, n_rand_pool))
                    cand = (truth[0], int(self.rand_spans_np[r, 0]))
                    if cand not in forb:
                        forb.add(cand)
                        wt.append(cand)
                tail_pool_hits += len(wt)
            else:
                wt, h_wt = self._draw_distinct_cpu(
                    truth[half - 1], 5, 1, 1 + tail_len, forb, rng, prefix_tuple=pref
                )
                tail_pool_hits += h_wt
            for j, sp in enumerate(wt):
                menus[i, 6 + j] = sp
                forb.add(sp)

            # 11..15: random real val spans
            rnd = []
            for _ in range(200):
                if len(rnd) == 5:
                    break
                r = int(rng.integers(0, n_rand_pool))
                cand = tuple(int(x) for x in self.rand_spans_np[r, :L])
                if cand not in forb:
                    forb.add(cand)
                    rnd.append(cand)
            for j, sp in enumerate(rnd):
                menus[i, 11 + j] = sp

            # Strict zero-collision assertion
            assert not (menus[i, 1:] == menus[i, 0:1]).all(axis=-1).any()

        stats = {
            "same_first_pool_hit_rate": same_pool_hits / (N * 5),
            "tail_seam_pool_hit_rate": tail_pool_hits / (N * 5),
        }
        return menus, stats

    def build_eval_mixed_menus(
        self,
        true_spans_8_np: np.ndarray,
        seed: int = 3030,
    ) -> dict:
        """Build 18-span simultaneous mixed-granularity menus (L in {2, 4, 8}, 6 spans per L)
        for Metric 3 Cases A, B, and C.

        Slot layout (indices 0..17, padded to width 8 with lens array):
          - L=2: slot 0 = target (A: true2, B: true2, C: decoy2), slots 1..5 = 5 hard decoys
          - L=4: slot 6 = target (A: true4, B: true4, C: decoy4), slots 7..11 = 5 hard decoys
          - L=8: slot 12 = target (A: true8, B: corrupted8 [true[:4]+wrong_seam4], C: decoy8),
                 slots 13..17 = 5 hard decoys
        All decoys per length are 2 same-first + 2 right-prefix/wrong-tail + 1 random (and +1 extra
        random/hard for Case C target slot), strictly deduplicated against the true spans.
        """
        rng = np.random.default_rng(seed)
        N = len(true_spans_8_np)
        n_rand_pool = len(self.rand_spans_np)

        lens = np.array([2] * 6 + [4] * 6 + [8] * 6, dtype=np.int64)
        case_a = np.zeros((N, 18, 8), dtype=np.int64)
        case_b = np.zeros((N, 18, 8), dtype=np.int64)
        case_c = np.zeros((N, 18, 8), dtype=np.int64)

        for i in range(N):
            t8 = tuple(int(x) for x in true_spans_8_np[i, :8])
            t4 = t8[:4]
            t2 = t8[:2]

            # Helper to draw 6 hard decoys for length L (2 same-first, 2 right-prefix/wrong-tail, 2 random)
            def draw_6_decoys(truth_L: tuple[int, ...], L: int, extra_forb: set | None = None):
                forb = {truth_L}
                if extra_forb:
                    forb |= extra_forb
                half = L // 2
                tail_len = L - half
                sf, _ = self._draw_distinct_cpu(truth_L[0], 2, 0, L, forb, rng)
                forb |= set(sf)
                if L == 2:
                    wt = []
                    for _ in range(200):
                        if len(wt) == 2:
                            break
                        r = int(rng.integers(0, n_rand_pool))
                        cand = (truth_L[0], int(self.rand_spans_np[r, 0]))
                        if cand not in forb:
                            forb.add(cand)
                            wt.append(cand)
                else:
                    wt, _ = self._draw_distinct_cpu(
                        truth_L[half - 1], 2, 1, 1 + tail_len, forb, rng, prefix_tuple=truth_L[:half]
                    )
                    forb |= set(wt)
                rnd = []
                for _ in range(200):
                    if len(rnd) == 2:
                        break
                    r = int(rng.integers(0, n_rand_pool))
                    cand = tuple(int(x) for x in self.rand_spans_np[r, :L])
                    if cand not in forb:
                        forb.add(cand)
                        rnd.append(cand)
                # Return 5 shared decoys [sf0, sf1, wt0, wt1, rnd0] and 1 extra decoy [rnd1] for Case C
                return sf + wt + [rnd[0]], rnd[1], forb

            d2_5, d2_c, _ = draw_6_decoys(t2, 2)
            d4_5, d4_c, _ = draw_6_decoys(t4, 4)

            # Build corrupted L=8 for Case B FIRST (true[:4] + seam-matched wrong 4-token tail)
            corrupt8_list, _ = self._draw_distinct_cpu(
                t8[3], 1, 1, 5, {t8}, rng, prefix_tuple=t8[:4]
            )
            corrupt8 = corrupt8_list[0]
            assert corrupt8[:4] == t8[:4] and corrupt8 != t8

            d8_5, d8_c, _ = draw_6_decoys(t8, 8, extra_forb={corrupt8})

            # Populate shared decoy slots (1..5, 7..11, 13..17)
            for arr in (case_a, case_b, case_c):
                for j, sp in enumerate(d2_5):
                    arr[i, 1 + j, :2] = sp
                for j, sp in enumerate(d4_5):
                    arr[i, 7 + j, :4] = sp
                for j, sp in enumerate(d8_5):
                    arr[i, 13 + j, :8] = sp

            # Case A: [true2, true4, true8] in target slots 0, 6, 12
            case_a[i, 0, :2] = t2
            case_a[i, 6, :4] = t4
            case_a[i, 12, :8] = t8

            # Case B: [true2, true4, corrupt8] in target slots 0, 6, 12
            case_b[i, 0, :2] = t2
            case_b[i, 6, :4] = t4
            case_b[i, 12, :8] = corrupt8

            # Case C: [decoy2, decoy4, decoy8] in target slots 0, 6, 12
            case_c[i, 0, :2] = d2_c
            case_c[i, 6, :4] = d4_c
            case_c[i, 12, :8] = d8_c

        return {"lens": lens, "case_a": case_a, "case_b": case_b, "case_c": case_c}


def sample_valid_cut_positions(
    c_batch: torch.Tensor,
    n_cuts: int,
    max_L: int,
    gen: torch.Generator,
) -> torch.Tensor:
    """Sample `n_cuts` query indices t in [1, T - max_L] per chunk in c_batch (B, T+1),
    preferring cuts whose true span c[b, t+1 : t+1+max_L] contains no PAD or EOS."""
    B, Tp1 = c_batch.shape
    T = Tp1 - 1
    max_t = T - max_L  # inclusive max query index t (so t+1+max_L <= T+1)
    n_cand_t = max_t  # t in 1..max_t (count = max_t)
    device = c_batch.device

    # Build sliding bad indicator over c[:, 1:]
    toks = c_batch[:, 1:]  # (B, T)
    bad = (toks == PAD) | (toks == EOS)
    bad_cs = torch.zeros((B, T + 1), dtype=torch.int32, device=device)
    torch.cumsum(bad, dim=1, out=bad_cs[:, 1:])
    # Query t predicts span starting at toks[:, t : t + max_L], for t in 1..max_t
    span_bad = bad_cs[:, 1 + max_L : 1 + max_t + max_L] - bad_cs[:, 1 : 1 + max_t]  # (B, max_t)
    valid = span_bad == 0  # (B, max_t)

    # Fallback: if any row has < n_cuts valid positions, allow all positions for that row
    row_ok = valid.sum(dim=1) >= n_cuts
    weights = torch.where(row_ok.unsqueeze(1), valid.float(), torch.ones_like(valid, dtype=torch.float32))
    rel = torch.multinomial(weights, n_cuts, replacement=False, generator=gen)  # (B, n_cuts) in 0..max_t-1
    return rel + 1  # query indices t in 1..max_t
