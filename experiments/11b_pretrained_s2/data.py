"""Fast GPU/CPU span index and hard-decoy menu builders for Experiment 11b (Qwen2.5, V=151,936).

Strictly separates wikitext-103 train SpanIndex (for P2 training) from wikitext-103 val SpanIndex
(for Metric 3 evaluation) — zero train/val decoy leakage. Uses int32 token IDs throughout.
"""
import numpy as np
import torch


class WikiSpanIndex:
    """CSR first_token -> real-span pool + empirical random real-span pool for int32 vocab."""

    def __init__(
        self,
        chunks_np: np.ndarray,
        vocab_size: int,
        max_len: int = 16,
        cap_per_tok: int = 256,
        rand_pool_size: int = 400_000,
        eos_id: int = 151643,
        seed: int = 1234,
        device: torch.device | None = None,
    ):
        self.vocab_size = int(vocab_size)
        self.max_len = int(max_len)
        self.eos_id = int(eos_id)
        rng = np.random.default_rng(seed)

        chunks_np = np.asarray(chunks_np, dtype=np.int32)
        M, C = chunks_np.shape
        W = C - max_len + 1
        assert W > 0

        # Shuffle chunk order so capping draws uniformly across articles
        shuf = chunks_np[rng.permutation(M)]

        # Exclude spans containing EOS
        bad = shuf == eos_id
        bad_cs = np.zeros((M, C + 1), dtype=np.int32)
        np.cumsum(bad, axis=1, out=bad_cs[:, 1:])
        valid_start = (bad_cs[:, max_len : max_len + W] - bad_cs[:, :W]) == 0
        vr, vc = np.nonzero(valid_start)
        n_valid = len(vr)
        assert n_valid > 0

        offsets_L = np.arange(max_len, dtype=np.int64)[None, :]
        n_rand = min(rand_pool_size, n_valid)
        rand_sel = rng.choice(n_valid, size=n_rand, replace=False) if n_valid > n_rand else np.arange(n_valid)
        rand_spans_np = shuf[vr[rand_sel, None], vc[rand_sel, None] + offsets_L]  # (n_rand, max_len) int32

        # Group by first_token, capping each token to cap_per_tok spans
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
        nonzero_v = np.nonzero(capped_counts > 0)[0]
        for v in nonzero_v.tolist():
            c_v = int(capped_counts[v])
            s_v = int(starts_all[v])
            o_v = int(tok_offset_np[v])
            sel_idx[o_v : o_v + c_v] = order[s_v : s_v + c_v]

        pool_r = vr[sel_idx]
        pool_c = vc[sel_idx]
        pool_spans_np = shuf[pool_r[:, None], pool_c[:, None] + offsets_L]  # (total_pool, max_len) int32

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
        cov = int((self.tok_count_np > 0).sum())
        ge5 = int((self.tok_count_np >= 5).sum())
        mem_mb = (self.pool_spans_np.nbytes + self.rand_spans_np.nbytes) / (1024 * 1024)
        return (
            f"WikiSpanIndex(max_L={self.max_len}, pool={len(self.pool_spans_np):,}, "
            f"rand={len(self.rand_spans_np):,}, cov={cov:,}/{self.vocab_size:,}, >=5={ge5:,}, ~{mem_mb:.1f} MB)"
        )

    def _sample_by_key_gpu(
        self,
        key_tok: torch.Tensor,
        n_draws: int,
        slice_start: int,
        slice_end: int,
        gen: torch.Generator,
    ) -> torch.Tensor:
        N = key_tok.shape[0]
        device = key_tok.device
        cnt = self.tok_count[key_tok]
        off = self.tok_offset[key_tok]
        u = torch.rand((N, n_draws), device=device, generator=gen)
        rel = torch.minimum(
            (u * cnt.clamp(min=1).unsqueeze(1).float()).long(),
            (cnt.clamp(min=1) - 1).unsqueeze(1),
        )
        idx = off.unsqueeze(1) + rel
        has_pool = (cnt > 0).unsqueeze(1)
        if not has_pool.all():
            fb = torch.randint(0, self.pool_spans.shape[0], (N, n_draws), device=device, generator=gen)
            idx = torch.where(has_pool, idx, fb)
        return self.pool_spans[idx, slice_start:slice_end].long()

    def sample_train_menus_gpu(
        self,
        true_span: torch.Tensor,
        L: int,
        n_same: int = 5,
        n_tail: int = 5,
        n_rand: int = 5,
        gen: torch.Generator | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Build (N, 16, L) training menus on GPU with exact-string deduplication against truth."""
        N = true_span.shape[0]
        device = true_span.device
        assert L <= self.max_len

        same_first = self._sample_by_key_gpu(true_span[:, 0], n_same, 0, L, gen)

        half = L // 2
        tail_len = L - half
        prefix = true_span[:, :half].unsqueeze(1).expand(N, n_tail, half)
        if L == 2:
            r_idx = torch.randint(0, self.rand_spans.shape[0], (N, n_tail), device=device, generator=gen)
            wrong_tail = self.rand_spans[r_idx, :1].long()
        else:
            seam_tok = true_span[:, half - 1]
            wrong_tail = self._sample_by_key_gpu(seam_tok, n_tail, 1, 1 + tail_len, gen)
        rp_wt = torch.cat([prefix, wrong_tail], dim=-1)

        rand_idx = torch.randint(0, self.rand_spans.shape[0], (N, n_rand), device=device, generator=gen)
        rand_neg = self.rand_spans[rand_idx, :L].long()

        cands = torch.cat([true_span.unsqueeze(1), same_first, rp_wt, rand_neg], dim=1)
        K = cands.shape[1]
        labels = torch.zeros((N, K), dtype=torch.float32, device=device)
        labels[:, 0] = 1.0

        same_as_truth = (cands[:, 1:, :] == true_span.unsqueeze(1)).all(dim=-1)
        valid_mask = torch.ones((N, K), dtype=torch.bool, device=device)
        valid_mask[:, 1:] = ~same_as_truth
        return cands, labels, valid_mask

    # ---- CPU helpers for clean zero-collision eval menus (Metric 3) ----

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
        out = []
        used = set(forbidden)
        c = int(self.tok_count_np[key_tok])
        o = int(self.tok_offset_np[key_tok])
        hits = 0

        if c > 0:
            n_try = min(c, max(40, n_draws * 8))
            idxs = rng.choice(c, size=n_try, replace=False) if c > n_try else rng.permutation(c)
            for rel in idxs:
                tail = tuple(int(x) for x in self.pool_spans_np[o + int(rel), slice_start:slice_end])
                cand = prefix_tuple + tail
                if cand not in used:
                    used.add(cand)
                    out.append(cand)
                    hits += 1
                    if len(out) == n_draws:
                        return out, hits

        n_rand_pool = len(self.rand_spans_np)
        tail_len = slice_end - slice_start
        for _ in range(300):
            if len(out) == n_draws:
                break
            r = int(rng.integers(0, n_rand_pool))
            tail = tuple(int(x) for x in self.rand_spans_np[r, :tail_len])
            cand = prefix_tuple + tail
            if cand not in used:
                used.add(cand)
                out.append(cand)
        assert len(out) == n_draws
        return out, hits

    def build_eval_16_menus(self, true_spans_np: np.ndarray, L: int, seed: int = 2026) -> tuple[np.ndarray, dict]:
        """Build strictly deduplicated (N, 16, L) hard-decoy menus on CPU."""
        rng = np.random.default_rng(seed + L * 131)
        N = len(true_spans_np)
        menus = np.zeros((N, 16, L), dtype=np.int64)
        half = L // 2
        tail_len = L - half
        n_rand_pool = len(self.rand_spans_np)
        sf_hits = tl_hits = 0

        for i in range(N):
            truth = tuple(int(x) for x in true_spans_np[i, :L])
            menus[i, 0] = truth
            forb = {truth}

            sf, h1 = self._draw_distinct_cpu(truth[0], 5, 0, L, forb, rng)
            sf_hits += h1
            for j, sp in enumerate(sf):
                menus[i, 1 + j] = sp
                forb.add(sp)

            pref = truth[:half]
            if L == 2:
                wt = []
                for _ in range(300):
                    if len(wt) == 5:
                        break
                    r = int(rng.integers(0, n_rand_pool))
                    cand = (truth[0], int(self.rand_spans_np[r, 0]))
                    if cand not in forb:
                        forb.add(cand)
                        wt.append(cand)
                tl_hits += len(wt)
            else:
                wt, h2 = self._draw_distinct_cpu(
                    truth[half - 1], 5, 1, 1 + tail_len, forb, rng, prefix_tuple=pref
                )
                tl_hits += h2
            for j, sp in enumerate(wt):
                menus[i, 6 + j] = sp
                forb.add(sp)

            rnd = []
            for _ in range(300):
                if len(rnd) == 5:
                    break
                r = int(rng.integers(0, n_rand_pool))
                cand = tuple(int(x) for x in self.rand_spans_np[r, :L])
                if cand not in forb:
                    forb.add(cand)
                    rnd.append(cand)
            for j, sp in enumerate(rnd):
                menus[i, 11 + j] = sp

            assert not (menus[i, 1:] == menus[i, 0:1]).all(axis=-1).any()

        return menus, {
            "same_first_pool_hit_rate": sf_hits / (N * 5),
            "tail_seam_pool_hit_rate": tl_hits / (N * 5),
        }

    def build_eval_mixed_menus_24(self, true_spans_16_np: np.ndarray, seed: int = 3030) -> dict:
        """Build 24-span simultaneous mixed-granularity menus spanning L in {2, 4, 8, 16} (6 per L).

        Slots:
          - L= 2: slot  0 target, slots  1.. 5 hard decoys
          - L= 4: slot  6 target, slots  7..11 hard decoys
          - L= 8: slot 12 target, slots 13..17 hard decoys
          - L=16: slot 18 target (A: true16, B: corrupt16 [true[:8]+wrong_seam8], C: decoy16), slots 19..23 hard decoys
        """
        rng = np.random.default_rng(seed)
        N = len(true_spans_16_np)
        n_rand_pool = len(self.rand_spans_np)
        lens = np.array([2] * 6 + [4] * 6 + [8] * 6 + [16] * 6, dtype=np.int64)
        case_a = np.zeros((N, 24, 16), dtype=np.int64)
        case_b = np.zeros((N, 24, 16), dtype=np.int64)
        case_c = np.zeros((N, 24, 16), dtype=np.int64)

        for i in range(N):
            t16 = tuple(int(x) for x in true_spans_16_np[i, :16])
            truths = {2: t16[:2], 4: t16[:4], 8: t16[:8], 16: t16}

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
                    for _ in range(300):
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
                for _ in range(300):
                    if len(rnd) == 2:
                        break
                    r = int(rng.integers(0, n_rand_pool))
                    cand = tuple(int(x) for x in self.rand_spans_np[r, :L])
                    if cand not in forb:
                        forb.add(cand)
                        rnd.append(cand)
                return sf + wt + [rnd[0]], rnd[1]

            corrupt16_list, _ = self._draw_distinct_cpu(t16[7], 1, 1, 9, {t16}, rng, prefix_tuple=t16[:8])
            corrupt16 = corrupt16_list[0]
            assert corrupt16[:8] == t16[:8] and corrupt16 != t16

            slot_starts = {2: 0, 4: 6, 8: 12, 16: 18}
            for L in (2, 4, 8, 16):
                st = slot_starts[L]
                extra = {corrupt16} if L == 16 else None
                d5, dc = draw_6_decoys(truths[L], L, extra_forb=extra)
                for arr in (case_a, case_b, case_c):
                    for j, sp in enumerate(d5):
                        arr[i, st + 1 + j, :L] = sp
                case_a[i, st, :L] = truths[L]
                case_b[i, st, :L] = corrupt16 if L == 16 else truths[L]
                case_c[i, st, :L] = dc

        return {"lens": lens, "case_a": case_a, "case_b": case_b, "case_c": case_c}


def sample_valid_cuts_gpu(
    c_batch: torch.Tensor,
    n_cuts: int,
    max_L: int,
    eos_id: int,
    gen: torch.Generator,
) -> torch.Tensor:
    """Sample `n_cuts` query indices t in [1, T - max_L] per sequence in c_batch (B, T+1)."""
    B, Tp1 = c_batch.shape
    T = Tp1 - 1
    max_t = T - max_L
    device = c_batch.device

    toks = c_batch[:, 1:]
    bad = toks == eos_id
    bad_cs = torch.zeros((B, T + 1), dtype=torch.int32, device=device)
    torch.cumsum(bad, dim=1, out=bad_cs[:, 1:])
    span_bad = bad_cs[:, 1 + max_L : 1 + max_t + max_L] - bad_cs[:, 1 : 1 + max_t]
    valid = span_bad == 0
    row_ok = valid.sum(dim=1) >= n_cuts
    weights = torch.where(row_ok.unsqueeze(1), valid.float(), torch.ones_like(valid, dtype=torch.float32))
    rel = torch.multinomial(weights, n_cuts, replacement=False, generator=gen)
    return rel + 1
